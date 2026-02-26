from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from sklearn.metrics import mean_squared_error

from sklearn.ensemble import HistGradientBoostingRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

PROCESS_DIR = "data/processed/"

DATE_COL = "date"
Y_COL = "chla_mean"

CALENDAR_COLS = ["month", "dayofyear", "dayofweek", "weekofyear"]
WEATHER_PREF = [
    "ssrd",
    "strd",
    "tp",
    "msl",
    "sp",
    "u10",
    "v10",
    "fg10",
    "ws10_mean",
    "wd10_sin",
    "wd10_cos",
    "t2m_mean_c",
    "t2m_max_c",
    "t2m_min_c",
    "d2m_mean_c",
    "rh2m_mean_pct",
    "vpd2m_mean_kpa",
    "sst_mean_c",
    "skt_mean_c",
    "u100",
    "v100",
]

LAGS = [1, 2, 3, 7]
VAL_FRAC = 0.10
TEST_FRAC = 0.20

HPO_BUDGET_TOTAL = 30  # TOTAL trials across all models
RANDOM_STATE = 42
MIN_OBS = 200

# If True, include y_lags as features (built from observed y only).
# If your missingness is heavy, this will reduce usable rows for prediction.
USE_Y_LAGS = True


@dataclass
class ModelSpec:
    name: str
    estimator: Any


def model_bank() -> Dict[str, ModelSpec]:
    # All of these handle NaNs in X
    return {
        "hgb": ModelSpec(
            "hgb",
            HistGradientBoostingRegressor(
                random_state=RANDOM_STATE,
                early_stopping=False,
            ),
        ),
        "xgb": ModelSpec(
            "xgb",
            XGBRegressor(
                random_state=RANDOM_STATE,
                n_estimators=800,
                tree_method="hist",
                n_jobs=-1,
            ),
        ),
        "cat": ModelSpec(
            "cat",
            CatBoostRegressor(
                random_state=RANDOM_STATE,
                verbose=False,
            ),
        ),
    }


def sample_trial(
    rng: np.random.RandomState,
    available: List[str],
) -> Tuple[str, Dict[str, Any]]:
    m = available[int(rng.randint(0, len(available)))]

    def _pick(seq):
        v = rng.choice(seq)
        return v.item() if isinstance(v, np.generic) else v

    if m == "hgb":
        params = {
            "max_iter": int(_pick([300, 600, 1000])),
            "learning_rate": float(_pick([0.03, 0.05, 0.1])),
            "max_depth": _pick([None, 6, 10]),
            "min_samples_leaf": int(_pick([10, 20, 50])),
            "l2_regularization": float(_pick([0.0, 0.1, 1.0])),
        }

    elif m == "cat":
        params = {
            "iterations": int(_pick([500, 1000, 2000])),
            "learning_rate": float(_pick([0.03, 0.05, 0.1])),
            "depth": int(_pick([4, 6, 8, 10])),
            "l2_leaf_reg": float(_pick([1.0, 3.0, 10.0])),
        }

    elif m == "xgb":
        params = {
            "n_estimators": int(_pick([500, 1000, 2000])),
            "learning_rate": float(_pick([0.03, 0.05, 0.1])),
            "max_depth": int(_pick([3, 5, 7, 10])),
            "subsample": float(_pick([0.6, 0.8, 1.0])),
            "colsample_bytree": float(_pick([0.6, 0.8, 1.0])),
            "reg_lambda": float(_pick([0.0, 1.0, 10.0])),
        }

    else:
        raise ValueError(f"Unknown model '{m}'")

    return m, params


def rmse(y: np.ndarray, yh: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y, yh)))


def choose_base_columns(df: pd.DataFrame) -> List[str]:
    cols: List[str] = []
    for c in WEATHER_PREF:
        if c in df.columns:
            cols.append(c)
    for c in CALENDAR_COLS:
        if c in df.columns and c not in cols:
            cols.append(c)
    return cols


# ---------- config (y-only feature engineering) ----------
LAGS: Tuple[int, ...] = (1, 2, 3, 7)
ROLL_WINDOWS: Tuple[int, ...] = (3, 7, 14)  # uses past values only (shifted by 1)


# ---------------- helpers ----------------


def _as_numeric_if_possible(v: Any) -> Any:
    # Fix cases like np.str_('0.8') coming out of your sampler.
    if isinstance(v, (np.str_, str)):
        s = str(v).strip()
        try:
            if "." in s or "e" in s.lower():
                return float(s)
            return int(s)
        except Exception:
            return s
    return v


def sanitize_params(params: Dict[str, Any]) -> Dict[str, Any]:
    return {k: _as_numeric_if_possible(v) for k, v in params.items()}


def log1p_safe(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    return np.log1p(np.clip(a, 0.0, None))


def expm1_safe(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    return np.expm1(a)


def first_usable_t(y: np.ndarray) -> int:
    y = np.asarray(y, float)
    for t in range(len(y)):
        if np.isnan(y[t]):
            continue

        ok = True

        for L in LAGS:
            j = t - int(L)
            if j < 0 or np.isnan(y[j]):
                ok = False
                break
        if not ok:
            continue

        for w in ROLL_WINDOWS:
            w = int(w)
            a = t - w
            if a < 0 or np.isnan(y[a:t]).any():
                ok = False
                break

        if ok:
            return t

    return len(y)
