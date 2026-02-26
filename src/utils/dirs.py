from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent.parent.parent

DATA_DIR = ROOT / "data"
RAW_DIR = ROOT / "data" / "raw"
PROCESS_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "output" / "reports"
RUNS_DIR = ROOT / "output" / "reports" / "runs"
RUNS_CSV = ROOT / "output" / "reports" / "search_runs.csv"
FINAL_RUNS_CSV = REPORT_DIR / "final_runs.csv"
PLOT_DIR = ROOT / "output" / "plots"
CACHE_DIR = ROOT / "cache"
TABLE_DIR = ROOT / "output" / "tables"
RISK_CACHE_FILE = CACHE_DIR / "risk" / "risk_cached.npz"
RISK_CACHE_META = CACHE_DIR / "risk" / "risk_cached_meta.json"
DATA_ROOT = CACHE_DIR / "chla" / "cmems_bal_plankton_l3_all"
ZARR_OUT = CACHE_DIR / "chla" / "baltic_chl_daily.zarr"


def empty_folder(folder: str | Path) -> None:
    p = Path(folder)
    if not p.exists() or not p.is_dir():
        raise NotADirectoryError(str(p))

    for item in p.iterdir():
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()
