from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.utils.evaluate import compute_metrics
from src.utils.objects import DataConfig, ModelConfig, TrainConfig, RunConfig
from src.utils.report import report_run
from src.model.naive import NaiveSeasonalDOY


def naive_seasonal_doy_pipeline(
    data_cfg: DataConfig,
    model_cfg: ModelConfig,  # kept for compatibility; not used
    train_cfg: TrainConfig,
    stage: str = "final",
) -> Dict[str, Any]:

    df = pd.read_csv(data_cfg.csv_path)
    df[data_cfg.datetime_col] = pd.to_datetime(df[data_cfg.datetime_col]).dt.normalize()
    df = df.sort_values(data_cfg.datetime_col).reset_index(drop=True)

    idx_all = pd.DatetimeIndex(df[data_cfg.datetime_col])
    y_all = pd.to_numeric(df[data_cfg.target_col], errors="coerce").to_numpy(
        dtype=float
    )

    n = len(y_all)
    n_train = max(1, int(round(n * data_cfg.split_ratio[0])))
    n_val = max(1, int(round(n * data_cfg.split_ratio[1])))
    n_train = min(n_train, n - 1)
    n_val_end = min(n_train + n_val, n - 1)

    fit_end = n_val_end  # train+val
    start_row = n_val_end
    horizon_req = int(getattr(data_cfg, "horizon"))
    horizon_eval = min(horizon_req, n - start_row)

    model = NaiveSeasonalDOY()

    t0 = time.perf_counter()
    model.fit(y=y_all, idx=idx_all, fit_end=fit_end)
    t_fit = time.perf_counter() - t0

    idx_pred = idx_all[start_row : start_row + horizon_eval]
    y_true = y_all[start_row : start_row + horizon_eval].astype(float, copy=False)

    t0 = time.perf_counter()
    y_pred = model.predict(idx_pred)
    t_fc = time.perf_counter() - t0

    metrics = compute_metrics(y_true, y_pred)

    run = RunConfig(
        model="naive_seasonal_doy",
        dataset=Path(data_cfg.csv_path).stem,
        seed=train_cfg.seed,
        n_train=int(n_train),
        n_val_end=int(n_val_end),
        start_row=int(start_row),
        train_horizon=1,
        forecast_horizon=int(horizon_eval),
        lookback=int(data_cfg.lookback),
        exog=False,  # forced
        score=float(metrics["score"]),
        kge=float(metrics["kge"]),
        rmse=float(metrics["rmse"]),
        mape=float(metrics["mape"]),
        mda=float(metrics["mda"]),
        t_fit_s=float(t_fit),
        t_forecast_s=float(t_fc),
        t_total_s=float(t_fit + t_fc),
    )

    cfg = {"data_cfg": data_cfg, "model_cfg": model_cfg, "train_cfg": train_cfg}

    report_run(
        run=run,
        cfg=cfg,
        y_true=y_true,
        y_pred=y_pred,
        idx=idx_pred,
        stage=stage,
    )

    return {
        "data_cfg": data_cfg,
        "model_cfg": model_cfg,
        "train_cfg": train_cfg,
        "metrics": metrics,
        "stage": stage,
        "eval_split": "test",
        "fit_rows": int(fit_end),
    }
