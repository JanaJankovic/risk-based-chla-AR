from typing import Any
from src.utils.model import seed_all
from src.utils.objects import (
    ModelConfig,
    TrainConfig,
    DataConfig,
)
from src.pipeline.hpo import random_search
from src.utils.dirs import PLOT_DIR, PROCESS_DIR, REPORT_DIR, empty_folder
from src.utils.report import empty_reports
from src.utils.search_space import *
from src.pipeline.regressor import regressor_pipeline
from src.pipeline.naive import naive_seasonal_doy_pipeline
from src.utils.config import K_AREAS, K_RANDOM_AREAS, SEED


SPLIT_RATIO = (0.6, 0.2, 0.2)
HORIZONS = [30, 180, 365]
LOOKBACK = 30
TARGET_COL = "chla_mean"
DATE_COL = "date"
TRIALS = 10


def run_regressor(
    csv_path, horizon: int, model_name: str = "xgboost", exog: bool = True
):
    data_cfg = DataConfig(
        csv_path=csv_path,
        target_col=TARGET_COL,
        datetime_col=DATE_COL,
        split_ratio=SPLIT_RATIO,
        horizon=horizon,
        lookback=LOOKBACK,
        exog=exog,
    )
    train_cfg = TrainConfig(seed=SEED)
    model_cfg = ModelConfig(name=model_name)

    if model_name == "ridge":
        space = space_ridge()
    elif model_name == "xgboost":
        space = space_xgb_tiny(SEED)

    random_search(
        SEED, TRIALS, space, data_cfg, model_cfg, train_cfg, regressor_pipeline
    )


def run_naive(csv_path, horizon: int):
    data_cfg = DataConfig(
        csv_path=csv_path,
        target_col=TARGET_COL,
        datetime_col=DATE_COL,
        split_ratio=SPLIT_RATIO,
        horizon=horizon,
        lookback=LOOKBACK,
        exog=False,
    )
    train_cfg = TrainConfig(seed=SEED)
    model_cfg = ModelConfig(name="naive")
    naive_seasonal_doy_pipeline(data_cfg, model_cfg, train_cfg)


def main():
    empty_folder(REPORT_DIR / "runs")
    empty_folder(PLOT_DIR)
    empty_reports()
    seed_all(SEED)

    total = K_AREAS + K_RANDOM_AREAS

    for i in range(1, total + 1):
        filename = f"area_0{i}.csv" if i < 10 else f"area_{i}.csv"
        csv_path = PROCESS_DIR / filename
        for h in HORIZONS:
            run_naive(csv_path, h)
            run_regressor(csv_path, h, model_name="ridge", exog=False)
            run_regressor(csv_path, h, model_name="xgboost", exog=False)

    # for i in range(1, K_AREAS + 1):
    #     csv_path = PROCESS_DIR / f"area_0{i}.csv"
    #     for h in HORIZONS:
    #         run_naive(csv_path, h)
    #         run_regressor(csv_path, h, model_name="ridge", exog=True)
    #         run_regressor(csv_path, h, model_name="xgboost", exog=True)
