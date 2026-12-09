![barraCUDA logo](images/barraCUDA_logo.png)

# barraCUDA

A full suite of tools for MERFISH processing: CZI/PSF conversion to OME-Zarr,
GPU image processing, spot decoding, Cellpose segmentation, 3D segmentation, and SpatialData export.

## Installation

The base package requires Python 3.12 or newer.
To install:
```bash
git clone https://github.com/mikejdeines/barraCUDA
cd barraCUDA
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
```

### NVIDIA GPU support

On a supported NVIDIA CUDA 12 system:

```bash
python -m pip install '.[cuda12]'
```

The image-processing filters, registration, and deconvolution require CuPy and
cuCIM. Installing the base package alone does not enable those operations.
CUDA packages require compatible NVIDIA hardware and drivers, therefore this package does not run
on macOS. Follow the [CuPy installation guide](https://docs.cupy.dev/en/stable/install.html)
and [RAPIDS system requirements](https://docs.rapids.ai/install/) for your host.

Optional KvikIO support can be installed with `python -m pip install '.[cuda12,kvikio]'`.
The code falls back to ordinary Zarr I/O when `kvikio.zarr.GDSStore` is unavailable.
Optional cuDF and cuML acceleration is detected if those packages are already
installed, but installing them is highly recommended.

### Cellpose segmentation

```bash
python -m pip install '.[cellpose]'
```

This extra installs Cellpose and PyTorch. Choose a PyTorch build compatible with
your GPU using the [PyTorch installation instructions](https://pytorch.org/get-started/locally/).
The environment's `torch==2.11.0+cu126` is a CUDA 12.8 build, and the package
metadata leaves that build selection to the environment.

## Usage

Import functions from their modules; there is no command-line entry point.

```python
from barracuda.image_conversion import convert_czi_to_ngff

convert_czi_to_ngff("sample.czi", "sample.zarr")
```

Conversion replaces an existing output .zarr store.

| Module | Purpose |
| --- | --- |
| `barracuda.image_conversion` | Convert CZI images and PSF TIFFs; extract DAPI |
| `barracuda.image_processing` | Normalize, register, filter, and deconvolve image stacks |
| `barracuda.decode_spots` | Decode MERFISH spots, filter calls, and generate QC plots |
| `barracuda.run_cellpose` | Segment nuclei in 3D with Cellpose-SAM |
| `barracuda.create_spatialdata` | Assemble transcript and nucleus data into SpatialData |

### From a converted image to SpatialData

```python
from barracuda.workflow import run_workflow

sdata = run_workflow(
    "sample.zarr",
    output_data="output_data",
    psf_path="psfs",  # directory containing converted PSF Zarr stores
    codebook_path="codebook.csv",
    experiment_json="experiment.json",
    dapi_channel=0,
    dapi_timepoint=0,
    bead_channel=None,
    min_size=3,
    min_intensity=0.1,
)
```

Set the zero-based channel and timepoint indices and decoding thresholds for your
experiment. Install both the `cuda12` and `cellpose` extras for the full workflow.
The run writes `processed.zarr`, decoding results in `decoded/`, `nuclei.parquet`,
and the final `spatialdata.zarr` inside the output directory. Use fresh output
paths for each run. Nuclei and transcripts share the stitched image origin.

### Mapping codebook readouts with `experiment.json`

`experiment.json` tells the decoder which image volume contains each barcode
readout. For a `codebook.csv` with the header `gene,bit1,bit2,bit3`, the file
could look like this:

```json
{
  "mappings": [
    {"readout": "bit1", "round": 0, "channel": 1},
    {"readout": "bit2", "round": 0, "channel": 2},
    {"readout": "bit3", "round": 1, "channel": 1}
  ]
}
```

`round` and `channel` are zero-based integer indices on the T and C axes of the
converted image (TCZYX). Here, `bit1` and `bit3` use the same channel in
successive imaging rounds. Set these indices from your acquisition layout.

Include one entry for every readout column and match its header exactly,
including capitalization. The decoder uses the codebook column order, so the
entries can appear in any order. It skips the metadata columns `name`, `gene`,
`id`, and `transcript_id` when matching readouts.
