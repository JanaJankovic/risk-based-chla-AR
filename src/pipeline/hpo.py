import time
from dataclasses import asdict, is_dataclass
from typing import Any, Callable, Dict, List

import numpy as np
from tqdm import tqdm

from src.utils.hpo import set_nested
from src.utils.analysis import pick_best_trial


def _to_jsonable(x: Any) -> Any:
    if is_dataclass(x):
        return asdict(x)
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    if isinstance(x, dict):
        return {k: _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    return repr(x)


def random_search(
    base_seed: int,
    n_trials: int,
    space: Dict[str, Any],
    data_cfg,
    model_cfg,
    train_cfg,
    pipeline_fn: Callable[..., Dict[str, Any]],
):

    rng = np.random.default_rng(base_seed)

    def pick(v):
        return v[int(rng.integers(0, len(v)))]

    pbar = tqdm(
        range(n_trials),
        desc="HPO",
        unit="trial",
        dynamic_ncols=True,
        smoothing=0.0,
    )

    t0_all = time.perf_counter()
    trials: List[Dict[str, Any]] = []
    for i in pbar:
        dcfg = data_cfg
        mcfg = model_cfg
        tcfg = train_cfg
        sampled: Dict[str, Any] = {}

        for k, options in space.items():
            if not isinstance(options, (list, tuple)) or len(options) == 0:
                raise TypeError(f"space['{k}'] must be a non-empty list/tuple")

            val = pick(options)
            sampled[k] = val

            if k.startswith("model_cfg."):
                mcfg = set_nested(mcfg, k[len("model_cfg.") :], val)
            elif k.startswith("train_cfg."):
                tcfg = set_nested(tcfg, k[len("train_cfg.") :], val)
            else:
                if hasattr(dcfg, k):
                    dcfg = set_nested(dcfg, k, val)
                elif hasattr(mcfg, k):
                    mcfg = set_nested(mcfg, k, val)
                elif hasattr(tcfg, k):
                    tcfg = set_nested(tcfg, k, val)
                else:
                    raise KeyError(f"Unknown hyperparameter key: {k}")

        t0 = time.perf_counter()
        res = pipeline_fn(dcfg, mcfg, tcfg, stage="search")
        dt = time.perf_counter() - t0

        trial_rec = {"trial_idx": int(i), "sampled": dict(sampled), "meta": res}
        trials.append(trial_rec)

        elapsed = time.perf_counter() - t0_all
        pbar.set_postfix(
            {
                "rmse": (
                    f"{res['metrics']['rmse']:.4f}"
                    if np.isfinite(res["metrics"]["rmse"])
                    else "nan"
                ),
                "mape": (
                    f"{res['metrics']['mape']:.4f}"
                    if np.isfinite(res["metrics"]["mape"])
                    else "nan"
                ),
                "t_s": f"{dt:.2f}",
                "avg_s": f"{(elapsed / (i + 1)):.2f}",
            }
        )

    best_trial = pick_best_trial(trials=trials)

    dcfg_best = best_trial["meta"]["data_cfg"]
    mcfg_best = best_trial["meta"]["model_cfg"]
    tcfg_best = best_trial["meta"]["train_cfg"]

    meta = pipeline_fn(dcfg_best, mcfg_best, tcfg_best, stage="final")

    return meta
