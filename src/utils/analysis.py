from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.utils.dirs import REPORT_DIR, RUNS_CSV, RUNS_DIR


# -------------------------
# lookup helpers (unchanged, but fixed safe name)
# -------------------------
def get_pred_path_for_run_id(run_id: str) -> Path:
    runs = pd.read_csv(RUNS_CSV)
    row = runs[runs["run_id"] == run_id]
    if row.empty:
        raise ValueError(f"run_id not found in runs.csv: {run_id}")
    return RUNS_DIR / row.iloc[0]["run_id"] / "pred.csv"


def pick_best_trial(trials: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not trials:
        raise ValueError("pick_best_trial: empty trials list")

    def score(t):
        s = float(t["meta"]["metrics"]["score"])
        return s if np.isfinite(s) else -np.inf

    return max(trials, key=lambda t: (score(t), -int(t["trial_idx"])))
