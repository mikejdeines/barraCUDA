import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import pandas as pd
import zarr

from barracuda.decode_spots import decode_images, map_codebook_to_experiment


class DecodingTest(TestCase):
    def test_decode_images_maps_readouts_and_writes_physical_centroids(self):
        with TemporaryDirectory() as tmp:
            image = Path(tmp) / "processed.zarr"
            root = zarr.open_group(image, mode="w")
            pixels = np.zeros((2, 2, 2, 8, 12), dtype=np.float32)
            pixels[0, 0] = 100  # Unmapped channel.
            pixels[1, 0, :, 2:5, 4:8] = 10  # Crosses the X tile boundary.
            pixels[0, 1, :, 5:8, 8:11] = 20
            pixels[0, 1, 0, 0, 0] = 20  # Below the spot size threshold.
            group = root.create_group("stitched")
            group.create_array("0", data=pixels)
            group.attrs["multiscales"] = [{"axes": list("tczyx"), "datasets": [{"path": "0"}]}]
            root.attrs["processed_fov_groups"] = [{
                "output_group": "stitched", "source_tile_metadata": {
                    "stage_x": 10, "stage_y": 20, "stage_z": 30,
                    "physical_pixel_size_x": 0.5, "physical_pixel_size_y": 0.25,
                    "physical_pixel_size_z": 2,
                },
            }]
            codebook = Path(tmp) / "codebook.csv"
            codebook.write_text("gene,bit1,bit2\nA,1,0\nB,0,1\n")
            experiment = Path(tmp) / "experiment.json"
            experiment.write_text(json.dumps({"mappings": [
                {"readout": "bit2", "round": 0, "channel": 1},
                {"readout": "bit1", "round": 1, "channel": 0},
            ]}))
            output = Path(tmp) / "decoded"
            spots = decode_images(
                image, codebook, output, min_size=3, min_intensity=0.1, experiment_json=experiment,
                tile_shape_zyx=(2, 8, 6), tile_overlap_zyx=(0, 0, 3), rebase_origin=False,
            )
            self.assertEqual(sorted((s["gene"], s["size"]) for s in spots), [("A", 24), ("B", 18)])
            csv = pd.read_csv(output / "decoded_spots.csv").set_index("gene").sort_index()
            self.assertEqual(csv.index.tolist(), ["A", "B"])
            np.testing.assert_allclose(csv[["x", "y", "z"]], [[12.75, 20.75, 31], [14.5, 21.5, 31]])

    def test_missing_codebook_readout_names_the_unmapped_bit(self):
        codebook = pd.DataFrame(columns=["gene", "bit1", "bit2"])
        with self.assertRaisesRegex(ValueError, "Missing experiment mapping for readouts: bit2"):
            map_codebook_to_experiment(codebook, [{"readout": "bit1", "round": 0, "channel": 1}])
