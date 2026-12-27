"""Study areas and file locations."""
from pathlib import Path

CACHE = Path("cache")
MODEL = Path("model/pondnet.pt")  # the trained network
OVERTURE_RELEASE = "2026-12-16.0"
BANDS = ["B02", "B03", "B04", "B08", "B11", "B12"]  # blue, green, red, near infrared, two shortwave infrared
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

# Used for training and for choosing settings. Never used as test areas.
EXTRA = {
    "Koyra": (89.30, 22.20),
    "Chakaria": (92.00, 22.20),
    "Noakhali": (91.10, 22.80),
    "Companiganj": (91.20, 22.80),
    "Cumilla": (90.95, 23.65),
    # Named by region because these windows do not follow local boundaries.
    "Southwest A": (89.10, 22.20),
    "Southwest C": (89.00, 22.45),
    "Southwest D": (89.75, 22.80),
    "Southwest E": (89.50, 22.70),
    "Southwest F": (89.45, 22.50),
    "Southwest G": (89.55, 23.05),
    "Southeast A": (91.45, 22.45),
    "Southeast B": (91.80, 22.45),
    "East A": (90.90, 23.40),
    "East B": (91.25, 23.25),
    "North A": (90.30, 24.70),
    # Large, shallow shrimp and fish ponds, which look much like salt fields.
    "Shrimp A": (89.20, 22.25),
    "Shrimp B": (89.25, 22.45),
    "Shrimp C": (89.45, 22.80),
    "Shrimp D": (89.70, 22.80),
}
# Extra areas kept back from training to choose the cut-off.
CHECK = ["Koyra", "Cumilla", "Southwest F", "Southeast B"]

# Marshes, salt fields and crop fields that look like water. Few ponds are mapped there, so the network
# learns only from their mapped water, ground that a land cover map shows as open land, and mapped salt fields.
LAND = {
    "Marsh A": (91.20, 24.90),
    "Marsh B": (91.15, 24.70),
    "Marsh C": (91.00, 24.40),
    "Marsh D": (91.10, 24.80),
    "Salt A": (91.88, 21.51),
    "Salt B": (91.85, 21.85),
    "Salt C": (91.95, 21.75),
    "Salt D": (91.90, 21.75),
    "Crops A": (89.35, 24.55),
    "Crops B": (88.85, 25.05),
    "Crops C": (91.05, 24.00),
    "Crops D": (89.45, 24.80),
}
# Kept back from training to measure false alarms on open land.
LAND_CHECK = ["Marsh D", "Salt D", "Crops D"]
ALL_AREAS = AREAS | EXTRA | LAND

# New areas with openly available 0.3 m images. Only used to check marked spots, never for training.
# Familiar areas were drawn at random between Dhaka and Cumilla, where the land is like the training areas.
FAMILIAR = {
    "Meghna A": (90.85, 23.60),
    "Meghna B": (90.75, 23.70),
    "Meghna C": (90.85, 23.85),
}
# Unfamiliar areas are three random places in the north, and a coast covered by salt fields.
UNFAMILIAR = {
    "Central": (90.55, 24.10),
    "Northeast A": (91.35, 24.55),
    "Northeast B": (92.10, 24.60),
    "South coast": (91.885, 21.60),
}
SHARP_AREAS = FAMILIAR | UNFAMILIAR

# A final test on ten places never used before. The network, its cut-off and this list were fixed before any result.
# Rule: every 0.05 degree window with at least 300 mapped ponds, away from all areas above, in random order (seed 2026),
# at least 0.3 degrees apart, keeping the first ten that fit in one satellite tile.
FRESH = {
    "Fresh 1": (91.95, 25.00),
    "Fresh 2": (89.70, 22.65),
    "Fresh 3": (91.10, 22.20),
    "Fresh 4": (90.95, 24.70),
    "Fresh 5": (91.55, 25.15),
    "Fresh 6": (89.10, 22.30),
    "Fresh 7": (90.80, 23.05),
    "Fresh 8": (91.00, 23.75),
    "Fresh 9": (90.70, 25.10),
    "Fresh 10": (91.75, 22.30),
}


def bbox(area):
    x, y = (ALL_AREAS | SHARP_AREAS | FRESH)[area]
    return x, y, x + SIZE_DEG, y + SIZE_DEG
