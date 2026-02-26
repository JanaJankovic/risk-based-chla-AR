import pandas as pd

from src.utils.dirs import RAW_DIR, PROCESS_DIR
from src.utils.era5 import OUT_DIR  # adjust if your dirs live elsewhere

DAILY_ALL = OUT_DIR / "daily_all_areas.csv"  # produced by your fetch script


def load_weather_daily_all() -> pd.DataFrame:
    w = pd.read_csv(DAILY_ALL, parse_dates=["date"])
    w["date"] = pd.to_datetime(w["date"]).dt.normalize()
    w["area_id"] = w["area_id"].astype(str)

    # drop junk columns if they exist
    w = w.drop(columns=["latitude", "longitude"], errors="ignore")

    # ensure no duplicate keys
    w = w.sort_values(["area_id", "date"])
    w = w.drop_duplicates(subset=["area_id", "date"], keep="last")
    return w


def merge_weather_into_area_files(weather_daily: pd.DataFrame) -> None:
    raw_files = sorted(RAW_DIR.glob("area_*.csv"))
    if not raw_files:
        raise FileNotFoundError(f"No raw area files found in {RAW_DIR}")

    PROCESS_DIR.mkdir(parents=True, exist_ok=True)

    for f in raw_files:
        df = pd.read_csv(f, parse_dates=["date"])
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()

        if "area_id" not in df.columns:
            # "area_01.csv" -> "1"
            df["area_id"] = str(int(f.stem.split("_")[-1]))
        else:
            df["area_id"] = df["area_id"].astype(str)

        df = df.drop(columns=["Unnamed: 0"], errors="ignore")

        dfj = df.merge(weather_daily, on=["area_id", "date"], how="left")
        out = PROCESS_DIR / f.name
        dfj.to_csv(out, index=False)
        print(f"{f.name}: {df.shape} -> {dfj.shape} saved -> {out}")


def main() -> None:
    weather_daily = load_weather_daily_all()
    if weather_daily.empty:
        raise RuntimeError(f"{DAILY_ALL} is empty or missing.")
    merge_weather_into_area_files(weather_daily)


if __name__ == "__main__":
    main()
