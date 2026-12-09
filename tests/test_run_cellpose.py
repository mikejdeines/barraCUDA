from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import zarr

from barracuda.run_cellpose import run_cellpose_on_ngff


class CellposeVolumeTest(TestCase):
    def test_one_model_call_per_tile_preserves_volume_labels_and_scores(self):
        for depth in (3, 1):
            with self.subTest(depth=depth), TemporaryDirectory() as tmp:
                path = Path(tmp) / "image.zarr"
                root = zarr.open_group(str(path), mode="w")
                pixels = np.zeros((1, 1, depth, 12, 24), dtype=np.float32)
                pixels[:, :, :, 4:8, 4:8] = 2
                pixels[:, :, :, 4:8, 16:20] = 3
                root.create_array("0", data=pixels)
                root.attrs["multiscales"] = [{
                    "axes": list("tczyx"),
                    "datasets": [{"path": "0", "coordinateTransformations": [
                        {"type": "scale", "scale": [1, 1, 2, 0.5, 0.5]}
                    ]}],
                }]

                def evaluate(image, **kwargs):
                    self.assertEqual(kwargs["do_3D"], depth > 1)
                    self.assertEqual(kwargs["z_axis"], 0 if depth > 1 else None)
                    self.assertEqual(kwargs["anisotropy"], 4 if depth > 1 else None)
                    return (image > 0).astype(np.int32), [None, None, image], None

                cellpose = Mock()
                evaluate_mock = cellpose.models.CellposeModel.return_value.eval
                evaluate_mock.side_effect = evaluate
                with patch.dict("sys.modules", {"cellpose": cellpose}):
                    result = run_cellpose_on_ngff(
                        path, Path(tmp) / "masks.parquet", 0, 0,
                        tile_size_yx=12, tile_overlap_yx=2, min_mask_voxels=1,
                    )
                self.assertEqual(evaluate_mock.call_count, 2)
                self.assertEqual(result.voxel_count.tolist(), [16 * depth] * 2)
                self.assertEqual(result.score.tolist(), [2, 3])

    def test_tile_overlap_writes_one_nucleus_with_global_z_bounds(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "image.zarr"
            pixels = np.zeros((1, 2, 4, 12, 24), dtype=np.float32)
            pixels[0, 1, 1:3, 4:8, 10:14] = 1
            pixels[0, 1, 0, 1, 2] = 1  # Too small to export.
            root = zarr.open_group(path, mode="w")
            root.create_array("0", data=pixels)
            root.attrs["multiscales"] = [{"datasets": [{"path": "0"}]}]
            root.attrs["tile_metadata"] = [{
                "ngff_group": "/", "stage_z": 10, "physical_pixel_size_z": 2,
            }]

            def evaluate(image, **kwargs):
                labels = (image > 0).astype(np.int32)
                labels[0] *= 2
                return labels, [None, None, image], None

            cellpose = Mock()
            cellpose.models.CellposeModel.return_value.eval.side_effect = evaluate
            with patch.dict("sys.modules", {"cellpose": cellpose}):
                result = run_cellpose_on_ngff(
                    path, Path(tmp) / "masks.parquet", 1, 0, tile_size_yx=12,
                    tile_overlap_yx=4, rebase_origin=False, min_mask_voxels=5,
                )
            self.assertEqual(len(result), 1)
            nucleus = result.iloc[0]
            self.assertEqual(nucleus.voxel_count, 32)
            self.assertEqual((nucleus.z_min_um, nucleus.z_max_um), (12, 14))
            np.testing.assert_allclose(nucleus.geometry.bounds, [9.5, 3.5, 13.5, 7.5])
