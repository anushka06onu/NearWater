"""Download the land cover map and the mapped salt fields for one area."""
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import rasterio
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT

from config import CACHE, bbox
from overture import fetch

URL = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{}_Map.tif"


def download_cover(area):
    z = np.load(CACHE / f"{area}.npz")
    rows, cols = z["bands"].shape[1:]
    x, y = bbox(area)[:2]
    tile = f"N{int(y // 3 * 3):02}E{int(x // 3 * 3):03}"
    with rasterio.open(URL.format(tile)) as src, WarpedVRT(
            src, crs=str(z["crs"]), transform=from_origin(z["grid"][0], z["grid"][3], 10, 10),
            width=cols, height=rows) as vrt:
        np.save(CACHE / f"cover_{area}.npy", vrt.read(1))
    land = fetch("base", "land_use", bbox(area), ["geometry", "class"])
    pq.write_table(land.filter(pc.equal(land["class"], "salt_pond")), CACHE / f"salt_{area}.parquet")
