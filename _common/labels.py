"""
Example of semantic label definitions used throughout the repo.
"""

ROAD, ROAD_WEAK, CROSSING, SIDEWALK, PARK = 0, 1, 2, 3, 4
BUILDING, WATER, TERRAIN_GRASS, TERRAIN_ROUGH, PARKING, TRAIN = 5, 6, 7, 8, 9, 10

INDICES = {
    "road": ROAD,
    "road_weak": ROAD_WEAK,
    "crossing": CROSSING,
    "sidewalk": SIDEWALK,
    "park": PARK,
    "building": BUILDING,
    "water": WATER,
    "terrain_grass": TERRAIN_GRASS,
    "terrain_rough": TERRAIN_ROUGH,
    "parking": PARKING,
    "train": TRAIN,
}

LABEL_NAMES = {v: k for k, v in INDICES.items()}

HARD_LABELS = frozenset({BUILDING, WATER})
