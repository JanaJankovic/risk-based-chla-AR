from dataclasses import asdict
from typing import Any, Dict
import random
import numpy as np

from src.utils.objects import ModelConfig
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.linear_model import LinearRegression


def seed_all(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)


def get_regressor_params(cfg: ModelConfig) -> Dict[str, Any]:
    name = cfg.name.lower()
    if name == "random_forest":
        return asdict(cfg.regressor_cfg.rf)
    if name == "xgboost":
        return asdict(cfg.regressor_cfg.xgb)
    if name == "ridge":
        return asdict(cfg.regressor_cfg.ridge)
    if name == "linear":
        return {}
    raise ValueError(name)


def build_regressor(cfg: ModelConfig) -> Any:
    name = cfg.name.lower()
    params = get_regressor_params(cfg)

    if name == "ridge":
        return Ridge(**params)

    if name == "random_forest":
        return RandomForestRegressor(**params)

    if name == "xgboost":
        return XGBRegressor(**params)

    if name == "linear":
        return LinearRegression()

    raise ValueError(f"Unknown regressor_name: {cfg.name}")
