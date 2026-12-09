"""Run the MERFISH workflow from a converted OME-Zarr image to SpatialData."""

from pathlib import Path
from typing import Any

from spatialdata import SpatialData

from .create_spatialdata import spatialdata_from_stores
from .decode_spots import decode_images
from .image_processing import process_zarr
from .run_cellpose import run_cellpose_on_ngff


def run_workflow(
	converted_image: str | Path,
	output_data: str | Path = "output_data",
	*,
	psf_path: str | Path,
	codebook_path: str | Path,
	experiment_json: str | Path | list[dict[str, Any]],
	dapi_channel: int,
	dapi_timepoint: int,
	min_size: int,
	min_intensity: float,
	bead_channel: int | None = None,
) -> SpatialData:
	"""Process one image and write intermediates and spatialdata.zarr under output_data.

	Channel and timepoint indices are zero-based. min_size and min_intensity
	are spot-decoding thresholds. Each run needs fresh output paths.
	"""
	output = Path(output_data)
	processed = output / "processed.zarr"
	decoded = output / "decoded"
	nuclei = output / "nuclei.parquet"
	spatialdata = output / "spatialdata.zarr"
	for path in (processed, decoded, nuclei, spatialdata):
		if path.exists():
			raise FileExistsError(f"Workflow output already exists: {path}")
	if output.resolve().is_relative_to(Path(converted_image).resolve()):
		raise ValueError("output_data must be outside the converted image store")

	processed = process_zarr(
		input_zarr_path=converted_image, output_path=processed, psf_path=psf_path,
		bead_channel=bead_channel, dapi_channel=dapi_channel, dapi_timepoint=dapi_timepoint,
	)
	decode_images(
		image_folder=processed, output_folder=decoded, codebook_path=codebook_path,
		experiment_json=experiment_json, min_size=min_size, min_intensity=min_intensity,
		rebase_origin=False,
	)
	run_cellpose_on_ngff(
		ngff_path=processed, output_parquet_path=nuclei, channel_index=dapi_channel,
		time_index=dapi_timepoint, rebase_origin=False,
	)
	return spatialdata_from_stores(
		nuclei_parquet=nuclei, transcripts_csv=decoded / "decoded_spots.csv", output_path=spatialdata,
	)
