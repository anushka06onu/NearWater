"""Turn satellite bands and open-map ponds into model inputs and labels."""
import numpy as np
import pyarrow.parquet as pq
import pyproj
import shapely
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy.ndimage import binary_dilation, binary_erosion

from config import BANDS, CACHE, LAND

FINE = 5  # labels are drawn at 2 m, then averaged to the 10 m satellite pixel
OPEN_LAND = (30, 40, 60, 90)  # grass, crops, bare ground and marsh in ESA WorldCover
UP = 2    # the network predicts at 5 m, two output pixels per satellite pixel along each side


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
    pond_id = np.zeros(fine["out_shape"], "int32")
    if ponds:
        pond_id = rasterize([(g, i + 1) for i, g in enumerate(ponds)], dtype="int32", **fine)
    share = (pond_id > 0).reshape(rows, FINE, cols, FINE).mean((1, 3))
    ignore = np.zeros((rows, cols), bool)
    if streams:  # mapped only as lines, so their true width is unknown
        ignore = rasterize([(g, 1) for g in streams], out_shape=(rows, cols), all_touched=True,
                           transform=from_origin(grid[0], grid[3], 10, 10), dtype="uint8") > 0
        ignore &= share == 0

    def nd(a, b):
        return (a - b) / (a + b + 1e-3)

    # Pixels outside a satellite pass are zero. Drop them and their neighbours.
    no_image = binary_dilation((bands == 0).any(0), iterations=4)
    ignore |= no_image
    pond_id[np.kron(no_image, np.ones((FINE, FINE), bool))] = 0

    # Each band is compared with the rest of the same image, so haze and season matter less.
    q1, mid, q3 = np.percentile(bands[:, ~no_image], (25, 50, 75), axis=1)[..., None, None]
    relative = (bands - mid) / (q3 - q1 + 1e-6)
    dates = bands.reshape(-1, len(BANDS), rows, cols)
    blue, green, red, nir, swir1, swir2 = dates.transpose(1, 0, 2, 3)
    ndwi, mndwi = nd(green, nir), nd(green, swir1)
    image = np.concatenate([relative.reshape(dates.shape), 3 * np.stack([ndwi, mndwi], 1)], 1)
    image = np.clip(image.reshape(-1, rows, cols), -5, 5).astype("float32")

    # Clear water that the open map does not show. Left out of training, but never out of testing.
    ndwi, mndwi = np.median(ndwi, 0), np.median(mndwi, 0)
    unmapped = (ndwi > 0) & (mndwi > 0.05) & (share <= 0.1)

    # In the marsh, salt and crop areas the open map misses most ponds, so ground beside trees, buildings
    # and water, where a missing pond is likely, is left out of training.
    known = ~unmapped
    if area in LAND:
        cover = np.load(CACHE / f"cover_{area}.npy")
        known &= binary_erosion(np.isin(cover, OPEN_LAND)) | (share > 0.1)
        # Old coastlines and salt fields can be drawn as water. Trust mapped water here only if it looks like water.
        known &= (share <= 0.1) | ((ndwi > 0) & (mndwi > 0.05))
        raw = pq.read_table(CACHE / f"salt_{area}.parquet")["geometry"].to_numpy(zero_copy_only=False)
        if len(raw):
            salt = rasterize(project(shapely.from_wkb(raw), crs), out_shape=(rows, cols),
                             transform=from_origin(grid[0], grid[3], 10, 10), dtype="uint8") > 0
            known |= salt
            pond_id[np.kron(salt, np.ones((FINE, FINE), bool))] = 0

    # The same labels on the 5 m grid that the network predicts.
    twice = np.kron(pond_id > 0, np.ones((UP, UP), "uint8"))
    fine_share = twice.reshape(rows * UP, FINE, cols * UP, FINE).mean((1, 3)).astype("float32")
    trusted = np.kron(~ignore & known, np.ones((UP, UP), "float32")).astype("float32")
    return dict(image=image, ndwi=ndwi, rgb=np.median(dates[:, [2, 1, 0]], 0), share=share, ignore=ignore,
                no_image=no_image, fine_share=fine_share, fine_weight=trusted, pond_id=pond_id, grid=grid, crs=crs)
