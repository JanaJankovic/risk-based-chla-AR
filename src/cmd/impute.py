import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, r2_score
from src.utils.dirs import PROCESS_DIR, REPORT_DIR
from src.utils.impute import *
from src.utils.evaluate import calculate_mda, kge, roughness

import warnings

warnings.filterwarnings(
    "ignore",
    message=r".*sklearn\.utils\.parallel\.delayed.*",
    category=UserWarning,
)


HARD_START_DATE = pd.Timestamp("1997-09-20")


def build_y_features_only(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    d = df.copy()
    d[DATE_COL] = pd.to_datetime(d[DATE_COL]).dt.normalize()

    exog_cols = [c for c in d.columns if c not in {DATE_COL, Y_COL}]
    y = d[Y_COL].astype(float)

    lag_df = pd.concat({f"y_lag{L}": y.shift(L) for L in LAGS}, axis=1)

    y_prev = y.shift(1)
    roll_df = pd.concat(
        {
            f"y_roll_mean{w}": y_prev.rolling(window=w, min_periods=w).mean()
            for w in ROLL_WINDOWS
        },
        axis=1,
    )

    y_feat_df = pd.concat([lag_df, roll_df], axis=1)
    d = pd.concat([d, y_feat_df], axis=1)

    y_feat_cols = list(y_feat_df.columns)
    return d, exog_cols, y_feat_cols


def split_obs_idx(d: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    obs = np.where(d[Y_COL].notna().to_numpy())[0]

    n = len(obs)
    n_test = max(1, int(round(n * TEST_FRAC)))
    n_val = max(1, int(round(n * VAL_FRAC)))
    n_train = max(1, n - n_val - n_test)

    train = obs[:n_train]
    val = obs[n_train : n_train + n_val]
    test = obs[n_train + n_val : n_train + n_val + n_test]
    return train, val, test


def hpo_select(
    d_feat: pd.DataFrame,
    X_cols: List[str],
) -> Dict[str, Any]:
    # Do NOT filter rows by y-feature completeness. NaNs in X are allowed by chosen models.
    X = d_feat[X_cols].replace([np.inf, -np.inf], np.nan)
    d2 = d_feat.reset_index(drop=True)
    X2 = X.astype(float)

    y2 = log1p_safe(d2[Y_COL].astype(float).to_numpy())
    tr, va, te = split_obs_idx(d2)

    ytr = y2[tr]
    yva = y2[va]
    yte = y2[te]

    Xtr = X2.iloc[tr]
    Xva = X2.iloc[va]
    Xte = X2.iloc[te]

    bank = model_bank()
    available = list(bank.keys())
    rng = np.random.RandomState(RANDOM_STATE)

    trials: List[Dict[str, Any]] = []

    pbar = tqdm(range(int(HPO_BUDGET_TOTAL)), desc="HPO (total trials)", unit="trial")
    for _ in pbar:
        name, params = sample_trial(rng, available)
        params = sanitize_params(params)

        est = clone(bank[name].estimator).set_params(**params)
        est.fit(Xtr, ytr)

        pred_va = est.predict(Xva)
        pred_va_raw = expm1_safe(np.asarray(pred_va, dtype=float))
        yva_raw = expm1_safe(yva)

        rmse_va = float(rmse(yva_raw, pred_va_raw))
        kge_va = float(kge(yva_raw, pred_va_raw)["kge"])
        mda_va = float(calculate_mda(yva_raw, pred_va_raw))
        rough_va = float(roughness(pred_va_raw))

        trials.append(
            {
                "name": name,
                "params": params,
                "kge": kge_va,
                "rmse": rmse_va,
                "mda": mda_va,
                "rough": rough_va,
            }
        )

        best_kge_so_far = max(t["kge"] for t in trials if np.isfinite(t["kge"]))
        best_rmse_so_far = min(t["rmse"] for t in trials)
        pbar.set_postfix(
            {
                "kge_best": f"{best_kge_so_far:.4f}",
                "rmse_best": f"{best_rmse_so_far:.4f}",
            }
        )

    # Primary selection: maximize KGE
    # Tiebreak: lower roughness, then lower RMSE
    trials.sort(key=lambda t: (-t["kge"], t["rough"], t["rmse"]))
    best = trials[0]

    best_name = best["name"]
    best_params = best["params"]

    est = clone(bank[best_name].estimator).set_params(**best_params)
    est.fit(Xtr, ytr)
    pred_va = est.predict(Xva)
    pred_te = est.predict(Xte)

    pred_va_raw = expm1_safe(np.asarray(pred_va, dtype=float))
    pred_te_raw = expm1_safe(np.asarray(pred_te, dtype=float))
    yva_raw = expm1_safe(yva)
    yte_raw = expm1_safe(yte)

    return {
        "status": "ok",
        "best_name": best_name,
        "best_params": best_params,
        "selection_rule": {"primary": "kge", "tiebreak": ["roughness", "rmse"]},
        "best_val_kge": float(best["kge"]),
        "best_val_rmse": float(best["rmse"]),
        "best_valmda": float(best["mda"]),
        "best_valroughness": float(best["rough"]),
        "val_metrics": {
            "kge": float(kge(yva_raw, pred_va_raw)["kge"]),
            "rmse": float(rmse(yva_raw, pred_va_raw)),
            "mape": float(mean_absolute_error(yva_raw, pred_va_raw)),
            "r2": float(r2_score(yva_raw, pred_va_raw)),
            "mda": float(calculate_mda(yva_raw, pred_va_raw)),
            "roughness": float(roughness(pred_va_raw)),
        },
        "test_metrics": {
            "kge": float(kge(yte_raw, pred_te_raw)["kge"]),
            "rmse": float(rmse(yte_raw, pred_te_raw)),
            "mape": float(mean_absolute_error(yte_raw, pred_te_raw)),
            "r2": float(r2_score(yte_raw, pred_te_raw)),
            "mda": float(calculate_mda(yte_raw, pred_te_raw)),
            "roughness": float(roughness(pred_te_raw)),
        },
        "n_obs_used": int(d2[Y_COL].notna().sum()),
        "n_rows_used": int(len(d2)),
        "models_available": list(model_bank().keys()),
    }


def refit_and_impute_autoregressive(
    d_feat: pd.DataFrame,
    exog_cols: List[str],
    y_feat_cols: List[str],
    best_name: str,
    best_params: Dict[str, Any],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    out = d_feat.copy()
    out[DATE_COL] = pd.to_datetime(out[DATE_COL]).dt.normalize()

    X_cols = exog_cols + y_feat_cols

    fit_mask = out[Y_COL].notna().to_numpy()

    bank = model_bank()
    est = clone(bank[best_name].estimator).set_params(**sanitize_params(best_params))
    est.fit(
        out.loc[fit_mask, X_cols].astype(float),
        log1p_safe(out.loc[fit_mask, Y_COL].astype(float).to_numpy()),
    )

    y_hist = out[Y_COL].astype(float).to_numpy()
    filled = 0

    pbar_ar = tqdm(range(len(out)), desc="AR fill", unit="row", leave=False)
    for t in pbar_ar:
        if not np.isnan(y_hist[t]):
            continue

        # compute what you can; leave missing features as NaN
        for L in LAGS:
            j = t - L
            if j >= 0 and not np.isnan(y_hist[j]):
                out.at[t, f"y_lag{L}"] = float(y_hist[j])

        for w in ROLL_WINDOWS:
            a = t - w
            if a >= 0:
                window = y_hist[a:t]
                if not np.isnan(window).any():
                    out.at[t, f"y_roll_mean{w}"] = float(np.mean(window))

        pred_log = float(est.predict(out.loc[[t], X_cols].astype(float)).reshape(-1)[0])
        pred = float(expm1_safe(pred_log))
        pred = float(np.clip(pred, 0.0, None))

        out.at[t, Y_COL] = pred
        y_hist[t] = pred
        filled += 1
        pbar_ar.set_postfix({"filled": filled})

    rep: Dict[str, Any] = {
        "status": "ok",
        "n_rows": int(len(out)),
        "n_fit_rows": int(fit_mask.sum()),
        "n_filled": int(filled),
        "remaining_missing": int(out[Y_COL].isna().sum()),
    }
    return out, rep


def write_report(path: Path, report: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def main() -> None:
    proc_dir = Path(PROCESS_DIR)
    rep_dir = Path(REPORT_DIR) / "data"
    rep_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(proc_dir.glob("area_*.csv"))
    if not files:
        raise RuntimeError(f"No area_*.csv files found in {proc_dir}")

    for proc_path in files:
        stem = proc_path.stem  # e.g., "area_01" or "area_001"
        rep_path = rep_dir / f"{stem}_imputation_report.json"

        df = pd.read_csv(proc_path, parse_dates=[DATE_COL])
        df[DATE_COL] = pd.to_datetime(df[DATE_COL]).dt.normalize()

        # hard cut by date
        df = df.loc[df[DATE_COL] >= HARD_START_DATE].reset_index(drop=True)
        raw_missing = df[Y_COL].isna().to_numpy().astype(int)

        d_feat, exog_cols, y_feat_cols = build_y_features_only(df)
        X_cols = exog_cols + y_feat_cols

        report: Dict[str, Any] = {
            "area_file_processed": str(proc_path),
            "hpo_budget_total": int(HPO_BUDGET_TOTAL),
            "hard_start_date": str(HARD_START_DATE.date()),
            "raw_missing_sum": int(raw_missing.sum()),
        }

        sel = hpo_select(d_feat, X_cols)
        report["stage1"] = sel

        d_filled, rep2 = refit_and_impute_autoregressive(
            d_feat=d_feat,
            exog_cols=exog_cols,
            y_feat_cols=y_feat_cols,
            best_name=sel["best_name"],
            best_params=sel["best_params"],
        )
        report["stage2"] = rep2

        d_filled["chla_imputed"] = raw_missing.astype(int)
        report["cutoff_start_date"] = str(df[DATE_COL].iloc[0].date())
        report["final_rows"] = int(len(d_filled))
        report["final_missing_sum"] = int(d_filled[Y_COL].isna().sum())

        print(
            f"[{stem}] raw_missing_sum={report['raw_missing_sum']} "
            f"filled={report['stage2']['n_filled']} final_missing_sum={report['final_missing_sum']} "
            f"cutoff_start_date={report['cutoff_start_date']} final_rows={report['final_rows']}"
        )

        # write only original columns + chla_imputed (drop temp y features)
        base_cols = list(df.columns)
        out = d_filled[base_cols + ["chla_imputed"]].copy()
        out.to_csv(proc_path, index=False)
        write_report(rep_path, report)
