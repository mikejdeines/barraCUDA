from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import dask.array as da
import numpy as np
import zarr
from scipy.ndimage import gaussian_filter

from barracuda.image_processing import process_stack, process_zarr, stitch_tiles_blockwise_tczyx


class ImageProcessingTest(TestCase):
    def test_stitch_subtracts_tile_backgrounds_and_averages_overlap(self):
        shape = (1, 1, 2, 3, 4)
        tiles = [da.full(shape, value, dtype=np.float32) for value in (15, 27)]
        stitched = stitch_tiles_blockwise_tczyx(
            tiles, [np.array([[5]]), np.array([[7]])], np.array([[0, 0, 0], [0, 0, 2]]),
            shape=(1, 1, 2, 3, 6), chunk_shape_zyx=(1, 2, 3),
        )
        expected = np.broadcast_to([10, 10, 15, 15, 20, 20], (1, 1, 2, 3, 6))
        np.testing.assert_array_equal(stitched.compute(), expected)

    def test_process_zarr_preserves_dapi_pixels_and_voxel_spacing(self):
        with TemporaryDirectory() as tmp:
            image = Path(tmp) / "converted.zarr"
            root = zarr.open_group(image, mode="w")
            pixels = np.arange(24, dtype=np.float32).reshape(1, 1, 2, 3, 4)
            tile = root.create_group("tile")
            tile.create_array("0", data=pixels)
            tile.attrs["multiscales"] = [{"axes": list("tczyx"), "datasets": [{"path": "0"}]}]
            root.attrs["tile_metadata"] = [{
                "ngff_group": "tile", "physical_pixel_size_z": 2.0,
                "physical_pixel_size_y": 0.5, "physical_pixel_size_x": 0.25,
            }]
            psfs = Path(tmp) / "psfs"
            psf = zarr.open_group(psfs / "default.zarr", mode="w")
            psf.create_array("0", data=np.ones((3, 3, 3), dtype=np.float32))
            psf.attrs["multiscales"] = [{"datasets": [{"path": "0"}]}]

            output = process_zarr(
                image, None, psfs, Path(tmp) / "processed.zarr", dapi_channel=0, dapi_timepoint=0,
            )
            stored = zarr.open_group(output, mode="r")
            self.assertEqual(stored["OME"].attrs["series"], ["stitched"])
            np.testing.assert_array_equal(stored["stitched/0"][:], pixels)
            dataset = stored["stitched"].attrs["multiscales"][0]["datasets"][0]
            self.assertEqual(dataset["coordinateTransformations"][0]["scale"], [1, 1, 2, 0.5, 0.25])

    def test_processing_filters_readouts_and_skips_only_the_selected_dapi_volume(self):
        pixels = np.zeros((2, 2, 4, 8, 8), dtype=np.float32)
        pixels[:, :, 2, 4, 4] = [[1, 2], [3, 4]]
        psf = np.ones((1, 1, 1), dtype=np.float32)
        sigma = 0.5
        with (
            patch("barracuda.image_processing.gaussian_backend", side_effect=gaussian_filter),
            patch("barracuda.image_processing.richardson_lucy_backend",
                  side_effect=lambda volume, psf, **kwargs: volume) as deconvolve,
        ):
            result = process_stack(
                pixels, None, ".", ".", precomputed_psfs=(psf, {}),
                highpass_sigma=sigma, lowpass_sigma=sigma, dapi_timepoint=1, dapi_channel=0,
            ).compute()
        self.assertEqual(deconvolve.call_count, 3)
        for t, c in np.ndindex(2, 2):
            volume = pixels[t, c]
            expected = volume
            if (t, c) != (1, 0):
                highpassed = np.maximum(volume - gaussian_filter(volume, sigma), 0)
                expected = gaussian_filter(highpassed, sigma)
            np.testing.assert_allclose(result[t, c], expected, atol=1e-6)
