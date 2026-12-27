"""Turn satellite bands and open-map ponds into model inputs and labels."""
import numpy as np
import pyarrow.parquet as pq
import pyproj
import shapely
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy.ndimage import maximum_filter, uniform_filter

from config import CACHE

FINE = 5  # labels are drawn at 2 m, then averaged to the 10 m satellite pixel
NDWI, MNDWI = 6, 7  # feature positions of the two standard water indices


def project(geometry, crs):
    tr = pyproj.Transformer.from_crs(4326, crs, always_xy=True).transform
    return shapely.transform(geometry, lambda c: np.c_[tr(c[:, 0], c[:, 1])])


def load(area):
    z = np.load(CACHE / f"{area}.npz")
    crs, grid = str(z["crs"]), z["grid"]
    bands = z["bands"].astype("float32") / 10000
    rows, cols = bands.shape[1:]

    raw = pq.read_table(CACHE / f"water_{area}.parquet")["geometry"].to_numpy(zero_copy_only=False)
    geom = project(shapely.from_wkb(raw), crs)
    kind = shapely.get_type_id(geom)
    ponds = sorted((g for g in geom[np.isin(kind, (3, 6))] if g.area > 0), key=lambda g: -g.area)
    streams = [g.buffer(12) for g in geom[np.isin(kind, (1, 5))]]

    fine = dict(out_shape=(rows * FINE, cols * FINE),
                transform=from_origin(grid[0], grid[3], 10 / FINE, 10 / FINE))
    pond_id = rasterize([(g, i + 1) for i, g in enumerate(ponds)], dtype="int32", **fine)
    share = (pond_id > 0).reshape(rows, FINE, cols, FINE).mean((1, 3))
    ignore = np.zeros((rows, cols), bool)
    if streams:  # mapped only as lines, so their true width is unknown
        ignore = rasterize([(g, 1) for g in streams], out_shape=(rows, cols), all_touched=True,
                           transform=from_origin(grid[0], grid[3], 10, 10), dtype="uint8") > 0
        ignore &= share == 0

    def nd(a, b):
        return (a - b) / (a + b + 1e-3)

    feats = []
    for season in range(2):
        blue, green, red, nir, swir1, swir2 = b = bands[6 * season:6 * season + 6]
        index = [nd(green, nir), nd(green, swir1), nd(nir, red)]
        feats += list(b) + index
        feats += [uniform_filter(i, 3) for i in index] + [uniform_filter(i, 7) for i in index]
        feats += [maximum_filter(index[0], 3), nir - uniform_filter(nir, 5)]
    return dict(x=np.array(feats, "float32"), share=share, ignore=ignore, pond_id=pond_id, grid=grid, crs=crs)
