def space_ridge() -> dict:
    return {
        "model_cfg.regressor_cfg.ridge.alpha": [1e-4, 1e-3, 1e-2, 1e-1, 1.0],
    }


def space_xgb_tiny(seed: int) -> dict:
    return {
        "model_cfg.regressor_cfg.xgb.n_estimators": [300, 500],
        "model_cfg.regressor_cfg.xgb.max_depth": [3, 6],
        "model_cfg.regressor_cfg.xgb.learning_rate": [0.05, 0.1],
        "model_cfg.regressor_cfg.xgb.random_state": [seed],
    }
