import os
import re

# building cube
SPATIAL_CHUNK = 256
TIME_CHUNK_FOR_COMPUTE = 30
CONSOLIDATE_AT_END = True
FORCE_CHL_VAR: str | None = "CHL"
CHL_CANDIDATES = ["CHL", "chl", "chlor_a", "CHL_OC4ME", "CHL1", "CHL_NN", "CHL_NN_1KM"]
NUM_WORKERS = max(4, (os.cpu_count() or 8) - 2)
DATE_RE = re.compile(r"(\d{8})")

# hotspot extraction
RISK_PERCENTILE = 98
CONNECTIVITY = 1  # 4 neighbors


PERSIST_L = 7
SPIKE_W = 15
MAG_STD = 2.0
W_M, W_F, W_P, W_K = 0.35, 0.25, 0.25, 0.15
EPS = 1e-12

SEASON_MONTHS = (6, 7, 8, 9)
Q = 0.90

MIN_AREA_PIXELS = 500
MAX_AREA_PIXELS = 5000

K_AREAS = 5

# filtering
MASK_CLOSING_ITERS = 2
MASK_OPENING_ITERS = 1
PRUNE_AFTER_CAP_OPENING_ITERS = 1

# random baseline regions
K_RANDOM_AREAS = 5
SEED = 142
RANDOM_MAX_TRIES = 2000


ROW_ORDER = ["NAIVE", "RIDGE", "XGBOOST"]
