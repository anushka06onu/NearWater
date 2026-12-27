"""Study areas and file locations."""
from pathlib import Path

CACHE = Path("cache")
OVERTURE_RELEASE = "2026-12-16.0"
SIZE_DEG = 0.05  # each area is about 5 km x 5 km

# South-west corner (lon, lat). Chosen because the open map already covers most of
# the visible water there (68-99% in a screening check of clear water), so labels are usable.
AREAS = {
    "Barishal": (90.30, 22.70),
    "Patuakhali": (90.35, 22.25),
    "Satkhira": (89.00, 22.35),
    "Banshkhali": (91.90, 22.45),
    "Pekua": (91.95, 22.25),
}

# Extra areas used for training and for choosing settings. Never used as test areas.
EXTRA = {
    "Koyra": (89.30, 22.20),
    "Chakaria": (92.00, 22.20),
    "Noakhali": (91.10, 22.80),
    "Companiganj": (91.20, 22.80),
    "Cumilla": (90.95, 23.65),
}
ALL_AREAS = AREAS | EXTRA


def bbox(area):
    x, y = ALL_AREAS[area]
    return x, y, x + SIZE_DEG, y + SIZE_DEG
