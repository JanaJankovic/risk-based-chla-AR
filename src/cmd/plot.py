from src.utils.config import K_AREAS
from src.utils.dirs import CACHE_DIR, PLOT_DIR, PROCESS_DIR
from src.utils.plots import (
    make_degradation_barplot_exog0,
    plot_map_overlay,
    plot_mask_overlays_on_map,
)


RUNS = [
    {"model": "xgboost"},
    {"model": "ridge"},
    {"model": "naive"},
]


def main() -> None:
    plot_map_overlay()
    make_degradation_barplot_exog0()

    # mask_dir = CACHE_DIR / "risk"
    # mask_paths = [
    #     mask_dir / "mask_00_threshold.npz",
    #     mask_dir / "mask_01_after_closing.npz",
    #     mask_dir / "mask_02_after_opening.npz",
    #     mask_dir / "mask_03_after_size_cap.npz",
    #     mask_dir / "mask_04_after_prune.npz",
    # ]
    # plot_mask_overlays_on_map(
    #     mask_paths, out_dir=PLOT_DIR / "risk_masks", color="red", alpha=0.55
    # )
