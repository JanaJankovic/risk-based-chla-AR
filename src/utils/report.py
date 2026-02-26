import csv
import json
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Union
import numpy as np
from src.utils.dirs import REPORT_DIR
from src.utils.objects import ModelConfig, RunConfig
import pandas as pd


Jsonable = Union[None, bool, int, float, str, Dict[str, Any], list]
RUNS_CSV_COLUMNS = (
    "run_id",
    "model",
    "dataset",
    "seed",
    "n_train",
    "n_val_end",
    "start_row",
    "train_horizon",
    "forecast_horizon",
    "lookback",
    "exog",
    "score",
    "kge",
    "rmse",
    "mape",
    "mda",
    "t_fit_s",
    "t_forecast_s",
    "t_total_s",
)


def generate_run_id(prefix: str = "run") -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    short = uuid.uuid4().hex[:8]
    return f"{prefix}_{ts}_{short}"


@contextmanager
def timed() -> Iterable[Dict[str, float]]:
    t0 = time.perf_counter()
    out: Dict[str, float] = {}
    try:
        yield out
    finally:
        out["elapsed_s"] = float(time.perf_counter() - t0)


def _json_default(x: Any) -> Jsonable:
    if is_dataclass(x):
        return asdict(x)
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, (np.integer, np.int64)):
        return int(x)
    if isinstance(x, (np.floating, np.float64)):
        return float(x)
    if isinstance(x, (np.ndarray,)):
        return x.tolist()
    return str(x)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )


def _coerce_1d(a: Any) -> np.ndarray:
    x = np.asarray(a)
    if x.ndim == 0:
        x = x.reshape(1)
    if x.ndim > 1:
        x = x.reshape(-1)
    return x.astype(np.float64, copy=False)


def write_pred_csv(
    path: Path,
    run_id: str,
    y_true: Any,
    y_pred: Any,
    idx: Optional[Sequence[Any]] = None,
) -> None:
    yt = _coerce_1d(y_true)
    yp = _coerce_1d(y_pred)
    n = int(min(len(yt), len(yp)))
    ts = list(idx)[:n] if idx is not None else list(range(n))

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "t", "step", "y_true", "y_pred"])
        for i in range(n):
            w.writerow([run_id, str(ts[i]), i, float(yt[i]), float(yp[i])])


def append_preds_long_parquet(
    parquet_path: Path,
    run_id: str,
    y_true: Any,
    y_pred: Any,
    idx: Optional[Sequence[Any]] = None,
) -> None:
    if pd is None:
        raise RuntimeError("pandas not available; cannot write parquet")

    yt = _coerce_1d(y_true)
    yp = _coerce_1d(y_pred)
    n = int(min(len(yt), len(yp)))
    ts = list(idx)[:n] if idx is not None else list(range(n))

    df = pd.DataFrame(
        {
            "run_id": [run_id] * n,
            "t": [str(x) for x in ts],
            "step": np.arange(n, dtype=int),
            "y_true": yt[:n],
            "y_pred": yp[:n],
        }
    )

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    if parquet_path.exists():
        old = pd.read_parquet(parquet_path)
        df = pd.concat([old, df], axis=0, ignore_index=True)
    df.to_parquet(parquet_path, index=False)


def _scalar_or_empty(v: Any) -> Any:
    if v is None:
        return ""
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float, str)):
        return v
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return str(v)


def filter_regressor_cfg(cfg: ModelConfig) -> Dict[str, Any]:
    rcfg = cfg.regressor_cfg
    name = (cfg.name or "").lower()
    if name == "xgboost":
        return {
            "n_estimators": rcfg.xgb.n_estimators,
            "max_depth": rcfg.xgb.max_depth,
            "learning_rate": rcfg.xgb.learning_rate,
            "subsample": rcfg.xgb.subsample,
            "colsample_bytree": rcfg.xgb.colsample_bytree,
            "reg_lambda": rcfg.xgb.reg_lambda,
            "reg_alpha": rcfg.xgb.reg_alpha,
            "n_jobs": rcfg.xgb.n_jobs,
            "random_state": rcfg.xgb.random_state,
        }
    if name == "ridge":
        return {"alpha": rcfg.ridge.alpha}

    return {}


def append_runs_csv(runs_csv: Path, run: RunConfig) -> None:
    runs_csv.parent.mkdir(parents=True, exist_ok=True)
    exists = runs_csv.exists()

    row = {k: _scalar_or_empty(getattr(run, k, None)) for k in RUNS_CSV_COLUMNS}

    with runs_csv.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(RUNS_CSV_COLUMNS))
        if not exists:
            w.writeheader()
        w.writerow(row)


def csv_row(run: RunConfig) -> Dict[str, Any]:
    d = asdict(run)
    out: Dict[str, Any] = {}
    for k in RUNS_CSV_COLUMNS:
        out[k] = _scalar_or_empty(d.get(k))
    return out


def report_run(
    run: RunConfig,
    cfg: Dict[str, Any],
    y_true: Any,
    y_pred: Any,
    idx: Optional[Sequence[Any]] = None,
    write_preds_long_parquet: bool = False,
    stage: str = "search",
) -> RunConfig:
    if not run.run_id:
        prefix = run.model or "run"
        run.run_id = generate_run_id(prefix=prefix)

    run_dir = REPORT_DIR / "runs" / run.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg_path = run_dir / "cfg.json"
    pred_path = run_dir / "pred.csv"

    if run.model != "naive":
        cfg = {
            "data": asdict(cfg["data_cfg"]),
            "model": filter_regressor_cfg(cfg["model_cfg"]),
            "train": asdict(cfg["train_cfg"]),
        }
    else:
        cfg = {
            "data": asdict(cfg["data_cfg"]),
        }

    write_json(cfg_path, cfg)
    write_pred_csv(pred_path, run_id=run.run_id, y_true=y_true, y_pred=y_pred, idx=idx)

    if write_preds_long_parquet:
        append_preds_long_parquet(
            REPORT_DIR / "preds_long.parquet",
            run_id=run.run_id,
            y_true=y_true,
            y_pred=y_pred,
            idx=idx,
        )

    append_runs_csv(REPORT_DIR / f"{stage}_runs.csv", run)
    return run


def empty_reports():
    path = REPORT_DIR / "search_runs.csv"
    df = pd.read_csv(path)
    df.iloc[0:0].to_csv(path, index=False)

    path = REPORT_DIR / "final_runs.csv"
    df = pd.read_csv(path)
    df.iloc[0:0].to_csv(path, index=False)
