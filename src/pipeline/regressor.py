from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Dict

from src.data.process import process_data
from src.utils.evaluate import compute_metrics
from src.model.regressor import RegressorAR
from src.utils.data import Y_COL
from src.utils.objects import DataConfig, ModelConfig, TrainConfig, RunConfig
from src.utils.report import report_run


def regressor_pipeline(
    data_cfg: DataConfig,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    stage: str = "search",  # "search" | "final"
) -> Dict[str, Any]:

    _, meta = process_data(data_cfg)

    reg = RegressorAR(
        cfg=model_cfg,
        meta=meta,
        lookback=int(data_cfg.lookback),
        y_col=Y_COL,
    )

    n_train = int(meta["n_train"])
    n_val_end = int(meta["n_val_end"])
    idx_all = meta["idx_all"]

    y_all = meta["y_all_unscaled"]

    horizon_req = int(getattr(data_cfg, "horizon"))

    # -------------------------
    # TRAIN
    # -------------------------
    fit_rows = n_train if stage == "search" else n_val_end

    t0 = time.perf_counter()
    reg.fit(fit_rows)
    t_fit = time.perf_counter() - t0

    # -------------------------
    # EVAL WINDOW
    # -------------------------
    if stage == "search":
        start_row = n_train
        end_row = n_val_end
        split_tag = "val"
    else:
        start_row = n_val_end
        end_row = len(y_all)
        split_tag = "test"

    horizon_eval = min(horizon_req, end_row - start_row)

    # -------------------------
    # FORECAST (strict AR rollout)
    # -------------------------
    t0 = time.perf_counter()
    out = reg.forecast(start_row=start_row, horizon=horizon_eval, idx_all=idx_all)
    t_fc = time.perf_counter() - t0

    y_pred = out["y_pred"].astype(float, copy=False)
    y_true = y_all[start_row : start_row + horizon_eval].astype(float, copy=False)

    metrics = compute_metrics(y_true, y_pred)

    run = RunConfig(
        model=model_cfg.name,
        dataset=Path(data_cfg.csv_path).stem,
        seed=train_cfg.seed,
        n_train=int(n_train),
        n_val_end=int(n_val_end),
        start_row=int(start_row),
        train_horizon=1,
        forecast_horizon=int(horizon_eval),
        lookback=int(data_cfg.lookback),
        exog=data_cfg.exog,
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
        idx=idx_all[run.start_row : run.start_row + run.forecast_horizon],
        stage=stage,
    )

    return {
        "data_cfg": data_cfg,
        "model_cfg": model_cfg,
        "train_cfg": train_cfg,
        "metrics": metrics,
        "stage": stage,
        "eval_split": split_tag,
        "fit_rows": int(fit_rows),
    }
