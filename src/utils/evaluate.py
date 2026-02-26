from typing import Dict

from sklearn.metrics import (
    mean_absolute_percentage_error,
)
import numpy as np


def _pearson_r(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    a = a.astype(np.float64, copy=False)
    b = b.astype(np.float64, copy=False)
    ac = a - a.mean()
    bc = b - b.mean()
    denom = np.sqrt((ac @ ac) * (bc @ bc)) + eps
    return float((ac @ bc) / denom)


def calculate_mda(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[ok], y_pred[ok]
    if y_true.size < 3:
        return float("nan")

    dy_t = np.diff(y_true)
    dy_p = np.diff(y_pred)
    s_t = np.sign(dy_t)
    s_p = np.sign(dy_p)

    nz = (s_t != 0) & (s_p != 0)
    if not np.any(nz):
        return float("nan")

    return float(np.mean(s_t[nz] == s_p[nz]))


def roughness(y_pred):
    y_pred = np.asarray(y_pred, float)
    y_pred = y_pred[np.isfinite(y_pred)]
    if len(y_pred) < 3:
        return float("inf")
    return float(np.mean(np.abs(np.diff(y_pred, n=2))))


def kge(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    eps: float = 1e-12,
) -> Dict[str, float]:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[ok], y_pred[ok]
    if y_true.size < 2:
        return {
            "kge": float("nan"),
            "r": float("nan"),
            "alpha": float("nan"),
            "beta": float("nan"),
        }

    r = _pearson_r(y_true, y_pred, eps=eps)

    std_t = float(np.std(y_true))
    std_p = float(np.std(y_pred))
    alpha = float(std_p / (std_t + eps))

    mean_t = float(np.mean(y_true))
    mean_p = float(np.mean(y_pred))
    beta = float(mean_p / (mean_t + eps))

    kge_val = float(
        1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2)
    )
    return {"kge": kge_val, "r": float(r), "alpha": alpha, "beta": beta}


def compute_metrics(y_true, y_pred) -> Dict[str, float]:
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[ok], y_pred[ok]

    keys = ["score", "kge", "rmse", "mape", "mda"]
    if y_true.size == 0:
        return {k: float("nan") for k in keys}

    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err * err)))

    kg = kge(y_true, y_pred)
    kge_val = float(kg["kge"])
    mda = float(calculate_mda(y_true, y_pred))

    nz = y_true != 0.0
    mape = (
        float(mean_absolute_percentage_error(y_true[nz], y_pred[nz]))
        if np.any(nz)
        else float("nan")
    )

    return {
        "score": kge_val,
        "kge": kge_val,
        "rmse": rmse,
        "mape": mape,
        "mda": mda,
    }
