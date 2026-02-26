import json
from typing import Any, List
import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler

from src.utils.config import K_AREAS

Y_COL = "y"
CALENDAR_COLS = [
    "month",
    "dayofyear",
    "dayofweek",
    "weekofyear",
]
NUMERIC_COLS = [
    "u10",
    "v10",
    "u100",
    "v100",
    "fg10",
    "msl",
    "sp",
    "tp",
    "ssrd",
    "strd",
    "t2m_mean",
    "t2m_max",
    "t2m_min",
    "d2m_mean",
    "d2m_max",
    "d2m_min",
    "sst_mean",
    "sst_max",
    "sst_min",
    "skt_mean",
    "skt_max",
    "skt_min",
    "ws10_mean",
    "wd10_mean_deg",
    "wd10_sin",
    "wd10_cos",
    "rh2m_mean_pct",
    "vpd2m_mean_kpa",
]


def json_dumps(obj: Any) -> str:
    return json.dumps(obj, indent=2, default=str)


def create_lags(
    df: pd.DataFrame,
    lookback: int,
    to_lag_columns: list[str],
) -> pd.DataFrame:
    if lookback <= 0:
        raise ValueError("lookback must be >= 1")

    base = df.copy()
    y = base[Y_COL]
    lag_cols = [c for c in to_lag_columns if c in base.columns]

    out = pd.DataFrame(index=base.index)

    for c in lag_cols:
        s = pd.to_numeric(base[c], errors="coerce")
        for k in range(1, lookback + 1):
            out[f"{c}_lag_{k}"] = s.shift(k)

    out[Y_COL] = y
    out = out.replace([np.inf, -np.inf], np.nan)
    return out.dropna()


def cyclic_encode_calendar_features(
    df: pd.DataFrame,
    calendar_cols: List[str],
) -> pd.DataFrame:
    cycle_map = {
        "month": (12, 1.0),
        "dayofyear": (366, 1.0),  # safe across leap years
        "dayofweek": (7, 0.0),
        "weekofyear": (53, 1.0),  # safe across leap years
    }

    out = df.copy()
    for col in calendar_cols:
        if col not in out.columns:
            continue

        key = col.lower().replace("_", "")
        P, offset = cycle_map.get(key, (None, None))
        if P is None:
            raise ValueError(f"Unknown calendar column '{col}'. Add it to cycle_map.")

        v = out[col].astype(float).to_numpy()
        a = 2.0 * np.pi * ((v - offset) / float(P))
        out[f"{col}_sin"] = np.sin(a).astype(np.float32)
        out[f"{col}_cos"] = np.cos(a).astype(np.float32)
        out = out.drop(columns=[col])

    return out


def add_area_dummies_bool(df: pd.DataFrame, area_id: int) -> pd.DataFrame:
    out = df.copy()
    for k in range(1, K_AREAS + 1):
        out[f"area_{k}"] = k == area_id

    return out


def split_scale_encode_df(
    dataset: pd.DataFrame, split_ratio: tuple[float, float, float], exog: bool = True
):

    if exog:
        numeric_cols = [
            c
            for c in dataset.columns
            if (any(p in c for p in NUMERIC_COLS) or c.startswith(f"{Y_COL}_lag_"))
        ]
    else:
        numeric_cols = [c for c in dataset.columns if c.startswith(f"{Y_COL}_lag_")]

    train_parts: list[pd.DataFrame] = []
    val_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    df = dataset.copy()
    n = len(df)
    n_train = int(n * split_ratio[0])
    n_val_end = n_train + int(n * split_ratio[1])

    train_parts.append(df.iloc[:n_train].copy())
    val_parts.append(df.iloc[n_train:n_val_end].copy())
    test_parts.append(df.iloc[n_val_end:].copy())

    train = pd.concat(train_parts, axis=0)
    val = pd.concat(val_parts, axis=0)
    test = pd.concat(test_parts, axis=0)

    numeric_scaler = RobustScaler()
    y_scaler = RobustScaler()

    numeric_scaler.fit(train[numeric_cols].astype(np.float32))
    y_scaler.fit(train[[Y_COL]].astype(np.float32))

    train.loc[:, numeric_cols] = numeric_scaler.transform(train[numeric_cols]).astype(
        np.float32
    )
    val.loc[:, numeric_cols] = numeric_scaler.transform(val[numeric_cols]).astype(
        np.float32
    )
    test.loc[:, numeric_cols] = numeric_scaler.transform(test[numeric_cols]).astype(
        np.float32
    )

    train.loc[:, [Y_COL]] = y_scaler.transform(train[[Y_COL]]).astype(np.float32)
    val.loc[:, [Y_COL]] = y_scaler.transform(val[[Y_COL]]).astype(np.float32)
    test.loc[:, [Y_COL]] = y_scaler.transform(test[[Y_COL]]).astype(np.float32)

    scalers = [
        {
            "area_id": "global",
            "numeric_scaler": numeric_scaler,
            "y_scaler": y_scaler,
        }
    ]

    return train, val, test, scalers
