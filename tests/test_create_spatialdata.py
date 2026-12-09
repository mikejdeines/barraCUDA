from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import geopandas as gpd
import numpy as np
from shapely.geometry import box
from spatialdata import read_zarr

from barracuda.create_spatialdata import spatialdata_from_stores


class SpatialDataTest(TestCase):
    def test_counts_by_gene_separate_nuclei_at_different_depths(self):
        with TemporaryDirectory() as tmp:
            nuclei = Path(tmp) / "nuclei.parquet"
            footprint = box(0, 0, 4, 4)
            gpd.GeoDataFrame(
                {"z_min_um": [1, 5, 9], "z_max_um": [2, 6, 10]},
                geometry=[footprint, footprint, footprint],
            ).to_parquet(nuclei)
            transcripts = Path(tmp) / "spots.csv"
            transcripts.write_text("gene,x,y,z\nB,1,1,1\nA,1,1,5\nA,2,2,6\nB,7,7,6\n")
            output = Path(tmp) / "spatialdata.zarr"
            spatialdata_from_stores(nuclei, transcripts, output)
            table = read_zarr(output).tables["table"]
            self.assertEqual(table.obs["instance_id"].tolist(), [0, 1, 2])
            np.testing.assert_array_equal(table[:, ["A", "B"]].X.toarray(), [[0, 1], [2, 0], [0, 0]])
