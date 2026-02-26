from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.model import build_regressor
from src.utils.objects import ModelConfig
from src.utils.data import Y_COL


class RegressorAR:
    """
    Assumptions:
    - numeric_scaler is RobustScaler with attributes: center_, scale_, feature_names_in_
    - y_scaler supports inverse_transform([[y_s]])
    - meta contains: features, scaled_df, base_df, scalers[0]["numeric_scaler"], scalers[0]["y_scaler"]
    """

    def __init__(
        self,
        cfg: ModelConfig,
        meta: dict,
        lookback: int,
        y_col: str = Y_COL,
    ) -> None:
        self.cfg = cfg
        self.lookback = int(lookback)
        self.y_col = y_col

        self.features = list(meta["features"])
        self.df_s = meta["scaled_df"]  # scaled full df
        self.df_u = meta["base_df"]  # unscaled full df

        scalers = meta["scalers"][0]
        self.numeric_scaler = scalers["numeric_scaler"]  # RobustScaler
        self.y_scaler = scalers["y_scaler"]

        self.model = build_regressor(self.cfg)

        self.X_all = self.df_s[self.features].to_numpy(np.float32, copy=False)
        self.y_all_s = self.df_s[self.y_col].to_numpy(np.float32, copy=False)
        self.y_all_u = self.df_u[self.y_col].to_numpy(np.float32, copy=False)

        # lag feature columns present in X
        self.y_lag_cols = [
            f"{self.y_col}_lag_{k}"
            for k in range(1, self.lookback + 1)
            if f"{self.y_col}_lag_{k}" in self.features
        ]
        self.y_lag_pos_in_X = {c: self.features.index(c) for c in self.y_lag_cols}

        # positions inside numeric_scaler feature order
        num_cols = list(self.numeric_scaler.feature_names_in_)
        self.y_lag_pos_in_num = {c: num_cols.index(c) for c in self.y_lag_cols}

        # cache for speed
        self._center = self.numeric_scaler.center_
        self._scale = self.numeric_scaler.scale_

    def fit(self, n_fit_rows: int) -> None:
        n = int(n_fit_rows)
        self.model.fit(self.X_all[:n], self.y_all_s[:n])

    def _inv_y(self, y_s: float) -> float:
        return float(self.y_scaler.inverse_transform([[float(y_s)]])[0, 0])

    def _scale_y_lags(self, y_hist_u: np.ndarray) -> np.ndarray:
        # y_hist_u contains the last lookback unscaled values, most recent at the end
        out = np.empty((len(self.y_lag_cols),), dtype=np.float32)
        for j, c in enumerate(self.y_lag_cols):
            lag_k = int(c.split("_")[-1])
            raw = float(y_hist_u[-lag_k])
            p = self.y_lag_pos_in_num[c]
            out[j] = np.float32(
                (raw - float(self._center[p])) / (float(self._scale[p]) + 1e-12)
            )
        return out

    def forecast(
        self,
        start_row: int,
        horizon: int,
        idx_all: pd.Index,
        pred_col: str = "y_pred",
    ) -> dict:
        start_row = int(start_row)
        horizon = int(horizon)

        win_idx = idx_all[start_row : start_row + horizon]

        # unscaled history drives AR
        y_hist_u = self.y_all_u[start_row - self.lookback : start_row].astype(
            np.float32, copy=True
        )
        y_pred_u = np.empty((horizon,), dtype=np.float32)

        for k in range(horizon):
            row = start_row + k
            x = self.X_all[row].copy()

            if self.y_lag_cols:
                lags_s = self._scale_y_lags(y_hist_u)
                for j, c in enumerate(self.y_lag_cols):
                    x[self.y_lag_pos_in_X[c]] = lags_s[j]

            y_s = float(self.model.predict(x.reshape(1, -1))[0])
            y_u = self._inv_y(y_s)

            y_pred_u[k] = np.float32(y_u)

            # advance history
            y_hist_u[:-1] = y_hist_u[1:]
            y_hist_u[-1] = np.float32(y_u)

        out_df = self.df_u.copy()
        out_df.loc[win_idx, pred_col] = y_pred_u

        return {"y_pred": y_pred_u, "df_raw_with_preds": out_df}
