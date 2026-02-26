from __future__ import annotations

import numpy as np
import pandas as pd


class NaiveSeasonalDOY:
    """
    Seasonal baseline:
    - fit: mean(y) for each day-of-year using y[:fit_end]
    - predict: for each future timestamp, output the learned mean for its day-of-year
    - fallback: global train mean for unseen DOY
    """

    def __init__(self) -> None:
        self.doy_mean: np.ndarray | None = None  # index 1..366 used
        self.global_mean: float = 0.0

    def fit(self, y: np.ndarray, idx: pd.Index, fit_end: int) -> None:
        y = np.asarray(y, float)
        idx = pd.to_datetime(idx)

        d = pd.DataFrame({"y": y[:fit_end]}, index=idx[:fit_end]).dropna()
        self.global_mean = float(d["y"].mean())

        doy = d.index.dayofyear.to_numpy()
        yv = d["y"].to_numpy()

        means = np.full(367, np.nan, dtype=float)  # 1..366
        for k in range(1, 367):
            sel = yv[doy == k]
            if sel.size:
                means[k] = float(sel.mean())

        self.doy_mean = means

    def predict(self, idx: pd.Index) -> np.ndarray:
        if self.doy_mean is None:
            raise RuntimeError("Call fit() before predict().")

        idx = pd.to_datetime(idx)
        doy = idx.dayofyear.to_numpy()

        out = np.empty((len(idx),), dtype=float)
        for i, k in enumerate(doy):
            v = self.doy_mean[int(k)]
            out[i] = v if np.isfinite(v) else self.global_mean
        return out
