from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class DataConfig:
    csv_path: str
    target_col: str
    datetime_col: str
    split_ratio: Tuple[float, float, float]
    horizon: int = 1
    lookback: int = 7
    stride: int = 1
    exog: bool = True
    calendar_cols = ["dayofweek", "month", "dayofyear"]
    nominal_cols = ["is_weekend"]
    numeric_cols = ["lag"]


@dataclass
class XGBParams:
    n_estimators: int = 500
    max_depth: int = 6
    learning_rate: float = 0.05
    subsample: float = 0.9
    colsample_bytree: float = 0.9
    reg_lambda: float = 1.0
    reg_alpha: float = 0.0
    n_jobs: int = -1
    random_state: int = 42


@dataclass
class RidgeParams:
    alpha: float = 1.0
    random_state: int = 42


@dataclass
class RegressorConfig:
    xgb: XGBParams = field(default_factory=XGBParams)
    ridge: RidgeParams = field(default_factory=RidgeParams)
    name: str = "xgboost"


@dataclass
class ModelConfig:
    regressor_cfg: RegressorConfig = field(default_factory=RegressorConfig)
    name: str = "model"


@dataclass
class TrainConfig:
    seed: int = 1


@dataclass(slots=True)
class RunConfig:
    # identity
    run_id: str = ""
    model: str = ""
    dataset: str = ""
    seed: int | None = None

    # data
    n_train: int | None = None
    n_val_end: int | None = None
    start_row: int | None = None
    train_horizon: int | None = None
    forecast_horizon: int | None = None
    lookback: int | None = None
    exog: bool | None = None

    # metrics (new)
    # convention: bigger is better
    score: float | None = None
    kge: float | None = None
    rmse: float | None = None
    mape: float | None = None
    mda: float | None = None

    # timing
    t_fit_s: float | None = None
    t_forecast_s: float | None = None
    t_total_s: float | None = None
