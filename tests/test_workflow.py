from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import geopandas as gpd
from shapely.geometry import box
from spatialdata import read_zarr

from barracuda import workflow
from barracuda.decode_spots import save_spots


class WorkflowTest(TestCase):
    def test_exports_spots_and_nuclei_in_stitched_coordinates(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "output_data"
            converted = Path(tmp) / "converted.zarr"
            processed = output / "processed.zarr"

            def process(**kwargs):
                self.assertEqual(kwargs["input_zarr_path"], converted)
                self.assertEqual(kwargs["output_path"], processed)
                self.assertEqual((kwargs["dapi_channel"], kwargs["dapi_timepoint"]), (2, 1))
                processed.mkdir(parents=True)
                return processed

            def decode(**kwargs):
                self.assertEqual(kwargs["image_folder"], processed)
                self.assertTrue(processed.exists())
                save_spots(
                    [{"gene": "A", "x": 12, "y": 22, "z": z} for z in (3, 8)],
                    kwargs["output_folder"] / "decoded_spots.csv",
                    rebase_origin=kwargs["rebase_origin"],
                )

            def segment(**kwargs):
                self.assertEqual(kwargs["ngff_path"], processed)
                self.assertEqual((kwargs["channel_index"], kwargs["time_index"]), (2, 1))
                self.assertFalse(kwargs["rebase_origin"])
                gpd.GeoDataFrame(
                    {"z_min_um": [2.0], "z_max_um": [4.0]}, geometry=[box(10, 20, 14, 24)]
                ).to_parquet(kwargs["output_parquet_path"])

            with (
                patch.object(workflow, "process_zarr", side_effect=process),
                patch.object(workflow, "decode_images", side_effect=decode),
                patch.object(workflow, "run_cellpose_on_ngff", side_effect=segment),
            ):
                result = workflow.run_workflow(
                    converted, output, psf_path="psfs", codebook_path="codes.csv",
                    experiment_json=[], dapi_channel=2, dapi_timepoint=1,
                    min_size=3, min_intensity=0.1,
                )
            self.assertEqual(result.tables["table"].X[0, 0], 1)
            stored = read_zarr(output / "spatialdata.zarr")
            self.assertEqual(stored.tables["table"].X[0, 0], 1)
            self.assertEqual(stored.points["transcripts"].compute()["z"].tolist(), [3, 8])

    def test_existing_output_or_output_inside_image_stops_before_processing(self):
        with TemporaryDirectory() as tmp:
            converted = Path(tmp) / "converted.zarr"
            converted.mkdir()
            occupied = Path(tmp) / "previous-run"
            occupied.mkdir()
            existing = occupied / "nuclei.parquet"
            existing.write_bytes(b"previous result")
            with patch.object(workflow, "process_zarr") as process:
                for output, error in [(occupied, FileExistsError), (converted / "output", ValueError)]:
                    with self.subTest(output=output), self.assertRaises(error):
                        workflow.run_workflow(
                            converted, output, psf_path="psfs", codebook_path="codes.csv",
                            experiment_json=[], dapi_channel=0, dapi_timepoint=0,
                            min_size=1, min_intensity=0.1,
                        )
                process.assert_not_called()
            self.assertEqual(existing.read_bytes(), b"previous result")
            self.assertFalse((converted / "output").exists())
