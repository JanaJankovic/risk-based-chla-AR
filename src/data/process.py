# -----------------------------
# process_data.py (torch-free, fixed return, adds y_log target)
# -----------------------------
import os
import numpy as np
import pandas as pd

from src.utils.objects import DataConfig
from src.utils.data import (
    Y_COL,
    CALENDAR_COLS,
    NUMERIC_COLS,
    cyclic_encode_calendar_features,
    split_scale_encode_df,
    create_lags,
)


def read_csv_with_dt(data_cfg: DataConfig) -> pd.DataFrame:
    df = pd.read_csv(data_cfg.csv_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    return df


def _build_meta(
    idx_all,
    y_all_unscaled,
    train_df,
    val_df,
    test_df,
    scalers,
    features,
    base_df,
    exog_cols,
) -> dict:
    n_train = len(train_df)
    n_val_end = n_train + len(val_df)
    train_end_ts = idx_all[n_train - 1] if n_train > 0 else None

    return {
        "idx_all": idx_all,
        "n_train": n_train,
        "n_val_end": n_val_end,
        "train_end_ts": train_end_ts,
        "y_all_unscaled": y_all_unscaled,  # this will be y_log (unscaled)
        "y_train": train_df[Y_COL],
        "y_val": val_df[Y_COL],
        "y_test": test_df[Y_COL],
        "scalers": scalers,
        "features": features,
        "base_df": base_df,
        "exog_cols": exog_cols,
    }


def feature_engineering(data_cfg: DataConfig):
    df_raw = read_csv_with_dt(data_cfg)
    df_raw[Y_COL] = df_raw[data_cfg.target_col].astype(float)

    if data_cfg.exog:
        df = create_lags(
            df_raw, lookback=data_cfg.lookback, to_lag_columns=NUMERIC_COLS + [Y_COL]
        )
        df = cyclic_encode_calendar_features(df, CALENDAR_COLS)
    else:
        df = create_lags(df_raw, lookback=data_cfg.lookback, to_lag_columns=[Y_COL])

    return df


def process_data(data_cfg: DataConfig):
    df = feature_engineering(data_cfg)
    idx_all = df.index
    y_all_unscaled = df[Y_COL].to_numpy(dtype=np.float32)  # y_log, not scaled

    train_df, val_df, test_df, scalers = split_scale_encode_df(
        df, split_ratio=data_cfg.split_ratio, exog=data_cfg.exog
    )

    features = [c for c in train_df.columns if c != Y_COL]

    meta = _build_meta(
        idx_all=idx_all,
        y_all_unscaled=y_all_unscaled,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        scalers=scalers,
        features=features,
        base_df=df,
        exog_cols=(NUMERIC_COLS + CALENDAR_COLS) if data_cfg.exog else [],
    )
    meta["exog"] = data_cfg.exog
    meta["scaled_df"] = pd.concat([train_df, val_df, test_df], axis=0).reset_index(
        drop=True
    )

    arrays = {
        "X_train": train_df[features].to_numpy(np.float32, copy=False),
        "y_train": train_df[Y_COL].to_numpy(np.float32, copy=False).reshape(-1),
        "X_val": val_df[features].to_numpy(np.float32, copy=False),
        "y_val": val_df[Y_COL].to_numpy(np.float32, copy=False).reshape(-1),
        "X_test": test_df[features].to_numpy(np.float32, copy=False),
        "y_test": test_df[Y_COL].to_numpy(np.float32, copy=False).reshape(-1),
        "input_shape": int(len(features)),
    }

    return arrays, meta
