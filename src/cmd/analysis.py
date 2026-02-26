from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.utils.dirs import REPORT_DIR, TABLE_DIR
from src.utils.config import ROW_ORDER

FINAL_RUNS_CSV = REPORT_DIR / "final_runs.csv"
TIMING_CSV = REPORT_DIR / "timing_by_model_overall.csv"

OUT_TIMING_TEX = TABLE_DIR / "table_timing_overall.tex"
OUT_GROUPSTATS_TEX = TABLE_DIR / "table_group_stats_by_horizon_exog0.tex"


def _row_label(model: str) -> Optional[str]:
    mf = str(model).lower().strip()
    if mf == "naive_seasonal_doy":
        return "NAIVE"
    if mf == "ridge":
        return "RIDGE"
    if mf in {"xgb", "xgboost"}:
        return "XGBOOST"
    return None


def _ensure_exists(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(str(path))


def _esc(s: str) -> str:
    return str(s).replace("_", r"\_")


def _fmt(v: float, nd: int) -> str:
    if v is None or not np.isfinite(v):
        return ""
    return f"{float(v):.{nd}f}"


def _fmt_bold(v: float, nd: int, bold: bool) -> str:
    s = _fmt(v, nd)
    if not s:
        return ""
    return rf"\textbf{{{s}}}" if bold else s


def _best_mask(values: np.ndarray, mode: str) -> np.ndarray:
    """
    mode:
      - "max": bigger is better
      - "min": smaller is better
    """
    x = np.asarray(values, dtype=np.float64)
    m = np.isfinite(x)
    if not m.any():
        return np.zeros_like(m, dtype=bool)

    xv = x[m]
    best = np.nanmax(xv) if mode == "max" else np.nanmin(xv)

    tol = 1e-12
    out = np.zeros_like(m, dtype=bool)
    out[m] = np.abs(xv - best) <= tol
    return out


def make_timing_table() -> None:
    _ensure_exists(TIMING_CSV)
    df = pd.read_csv(TIMING_CSV)

    # Supports both schemas:
    #  - new: model,total_time,average_train,average_forecast
    #  - old: pipeline,model,total_time,average_train,average_forecast
    if "model" not in df.columns:
        raise ValueError(f"{TIMING_CSV} missing column: model")

    if "pipeline" in df.columns:
        df["model_label"] = df["pipeline"].astype(str) + "/" + df["model"].astype(str)
    else:
        df["model_label"] = df["model"].astype(str)

    need = {"total_time", "average_train", "average_forecast"}
    miss = need - set(df.columns)
    if miss:
        raise ValueError(f"{TIMING_CSV} missing columns: {sorted(miss)}")

    out_num = df.set_index("model_label")[list(need)].copy()
    out_num.columns = ["Total sum (s)", "Train mean (s)", "Forecast mean (s)"]
    out_num = out_num.apply(pd.to_numeric, errors="coerce")

    # stable ordering: match your ROW_ORDER when possible
    def _match_key(idx: str) -> str:
        s = str(idx).lower()
        if "naive" in s or "climatology" in s or "seasonal" in s or "persistence" in s:
            return "NAIVE"
        if "ridge" in s:
            return "RIDGE"
        if "xgb" in s or "xgboost" in s:
            return "XGBOOST"
        return ""

    if ROW_ORDER:
        keys = pd.Series([_match_key(i) for i in out_num.index], index=out_num.index)
        keep = []
        for k in ROW_ORDER:
            keep.extend(keys[keys == k].index.tolist())
        rest = [m for m in out_num.index if m not in keep]
        out_num = out_num.loc[keep + rest]

    def fmt(v: float, nd: int, bold: bool) -> str:
        if not np.isfinite(v):
            return ""
        s = f"{float(v):.{nd}f}"
        return f"\\textbf{{{s}}}" if bold else s

    out = out_num.astype(object)
    for col, nd in [
        ("Total sum (s)", 2),
        ("Train mean (s)", 2),
        ("Forecast mean (s)", 2),
    ]:
        vals = out_num[col].to_numpy(dtype=float)
        finite = vals[np.isfinite(vals)]
        best = finite.min() if finite.size else float("nan")
        for i, v in enumerate(vals):
            out.iloc[i, out.columns.get_loc(col)] = fmt(
                v, nd, np.isfinite(v) and np.isclose(v, best, rtol=0, atol=1e-12)
            )

    tex = out.to_latex(na_rep="", escape=False, index=True)

    OUT_TIMING_TEX.parent.mkdir(parents=True, exist_ok=True)
    OUT_TIMING_TEX.write_text(tex, encoding="utf-8")


def make_group_stats_table_exog0(horizon: int = 365) -> None:
    _ensure_exists(FINAL_RUNS_CSV)
    df = pd.read_csv(FINAL_RUNS_CSV)

    need = {"model", "dataset", "exog", "kge", "rmse", "mape"}
    miss = need - set(df.columns)
    if miss:
        raise ValueError(f"{FINAL_RUNS_CSV} missing columns: {sorted(miss)}")

    # horizon column
    if "forecast_horizon" in df.columns:
        h_col = "forecast_horizon"
    elif "train_horizon" in df.columns:
        h_col = "train_horizon"
    else:
        raise ValueError("Missing horizon column: forecast_horizon (or train_horizon)")

    # filter exog=0 and horizon
    df["exog"] = pd.to_numeric(df["exog"], errors="coerce")
    df = df[df["exog"] == 0].copy()
    if df.empty:
        raise ValueError("No rows with exog=0.")

    df[h_col] = pd.to_numeric(df[h_col], errors="coerce")
    df = df[df[h_col] == int(horizon)].copy()
    if df.empty:
        raise ValueError(f"No rows for horizon={horizon} with exog=0.")

    # model mapping
    df["row"] = [_row_label(m) for m in df["model"].astype(str)]
    df = df[df["row"].notna()].copy()
    if df.empty:
        raise ValueError("No rows matched model mapping. Fix _row_label().")

    for c in ["kge", "rmse", "mape"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # area parsing -> group
    def _area_num(ds: str) -> int:
        s = str(ds)
        digits = "".join(ch for ch in s if ch.isdigit())
        return int(digits) if digits else 0

    df["area_n"] = df["dataset"].map(_area_num)
    df["group"] = np.where(
        df["area_n"].between(6, 10),
        "RANDOM",
        np.where(df["area_n"].between(1, 5), "SELECTED", ""),
    )
    df = df[df["group"].isin(["SELECTED", "RANDOM"])].copy()
    if df.empty:
        raise ValueError("No datasets matched area split (1–10).")

    # dedupe per (dataset, row, horizon)
    key_cols = ["dataset", "row", h_col]
    if "score" in df.columns:
        df["score"] = pd.to_numeric(df["score"], errors="coerce")
        df = (
            df.sort_values(
                key_cols + ["score", "kge", "rmse", "mape"],
                ascending=[True, True, True, False, False, True, True],
            )
            .drop_duplicates(key_cols, keep="first")
            .copy()
        )
    else:
        df = (
            df.sort_values(
                key_cols + ["kge", "rmse", "mape"],
                ascending=[True, True, True, False, True, True],
            )
            .drop_duplicates(key_cols, keep="first")
            .copy()
        )

    # stats per (group, model)
    stats = (
        df.groupby(["group", "row"])[["kge", "rmse", "mape"]]
        .agg(
            kge_max=("kge", "max"),
            kge_mean=("kge", "mean"),
            kge_std=("kge", "std"),
            rmse_min=("rmse", "min"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            mape_min=("mape", "min"),
            mape_mean=("mape", "mean"),
            mape_std=("mape", "std"),
        )
        .reset_index()
        .rename(columns={"row": "model"})
    )

    def fmt(v: float, nd: int = 3) -> str:
        if v is None or not np.isfinite(v):
            return ""
        return f"{float(v):.{nd}f}"

    def get(group: str, model: str, key: str) -> str:
        sub = stats[(stats["group"] == group) & (stats["model"] == model)]
        if sub.empty:
            return ""
        return fmt(float(sub.iloc[0][key]))

    # ---- build EXACT table structure ----
    # columns: (RANDOM, model) then (SELECTED, model)
    cols = pd.MultiIndex.from_product(
        [["SELECTED", "RANDOM"], ["NAIVE", "RIDGE", "XGB"]],
        names=["group", "model"],
    )

    # rows: metric as a separate first column visually; stats in second column
    # We'll use a 2-level index: (metric, stat)
    idx = pd.MultiIndex.from_tuples(
        [
            ("KGE", "max"),
            ("KGE", "mean"),
            ("KGE", "std"),
            ("RMSE", "min"),
            ("RMSE", "mean"),
            ("RMSE", "std"),
            ("MAPE", "min"),
            ("MAPE", "mean"),
            ("MAPE", "std"),
        ],
        names=["metric", "stat"],
    )

    out = pd.DataFrame(index=idx, columns=cols, dtype=object)

    # map XGB label to your internal row name XGBOOST
    def mkey(col_model: str) -> str:
        if col_model == "XGB":
            return "XGBOOST"
        return col_model

    for g in ["SELECTED", "RANDOM"]:
        for cm in ["NAIVE", "RIDGE", "XGB"]:
            m = mkey(cm)
            out.loc[("KGE", "max"), (g, cm)] = get(g, m, "kge_max")
            out.loc[("KGE", "mean"), (g, cm)] = get(g, m, "kge_mean")
            out.loc[("KGE", "std"), (g, cm)] = get(g, m, "kge_std")

            out.loc[("RMSE", "min"), (g, cm)] = get(g, m, "rmse_min")
            out.loc[("RMSE", "mean"), (g, cm)] = get(g, m, "rmse_mean")
            out.loc[("RMSE", "std"), (g, cm)] = get(g, m, "rmse_std")

            out.loc[("MAPE", "min"), (g, cm)] = get(g, m, "mape_min")
            out.loc[("MAPE", "mean"), (g, cm)] = get(g, m, "mape_mean")
            out.loc[("MAPE", "std"), (g, cm)] = get(g, m, "mape_std")

    # LaTeX: 2 index cols + 6 data cols
    # Use booktabs-friendly spec; no extra tuple printing.
    colspec = "ll" + "c" * 6
    tex = out.to_latex(
        na_rep="",
        escape=False,
        index=True,
        multicolumn=True,
        multicolumn_format="c",
        column_format=colspec,
    )

    out_path = TABLE_DIR / f"table_group_stats_layout_h{int(horizon)}_exog0.tex"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(tex, encoding="utf-8")


def time_csv():
    search_runs = REPORT_DIR / "search_runs.csv"
    final_runs = REPORT_DIR / "final_runs.csv"
    df = pd.concat(
        [pd.read_csv(search_runs), pd.read_csv(final_runs)], ignore_index=True
    )

    base = df.groupby(["model"], as_index=False).agg(
        total_time=("t_total_s", "sum"),
        average_train=("t_fit_s", "mean"),
        average_forecast=("t_forecast_s", "mean"),
    )

    base.to_csv(REPORT_DIR / "timing_by_model_overall.csv", index=False)


def main() -> None:
    time_csv()
    make_timing_table()
    make_group_stats_table_exog0()
