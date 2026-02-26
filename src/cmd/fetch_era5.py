import time
from pathlib import Path
from typing import Dict
import cdsapi
import numpy as np
import pandas as pd
from src.utils.era5 import *


def retrieve_timeseries_zip(
    area_id: str, lat: float, lon: float, out_zip: Path, retries: int = 10
) -> None:
    if out_zip.exists() and out_zip.stat().st_size > 0:
        return
    c = cdsapi.Client()
    req = {
        "variable": VARS_LONG,
        "location": {"latitude": float(lat), "longitude": float(lon)},
        "date": [f"{START}/{END}"],
        "data_format": "csv",
    }
    tmp = out_zip.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    for attempt in range(retries):
        try:
            c.retrieve(DATASET_TS, req, str(tmp))
            tmp.replace(out_zip)
            return
        except Exception as e:
            tmp.unlink(missing_ok=True)
            time.sleep(min(180, 2**attempt))
            if attempt == retries - 1:
                raise e


def normalize_columns_to_short(df: pd.DataFrame) -> pd.DataFrame:
    """
    Make the dataframe use canonical ERA5 short names where possible.
    Handles cases where CDS returns long names or short names or minor variants.
    """
    out = df.copy()
    cols = list(out.columns)

    # basic cleanup
    ren = {}
    for c in cols:
        cc = c.strip()
        # unify time column name later; keep here
        ren[c] = cc
    out = out.rename(columns=ren)

    # map long -> short if present
    ren2 = {}
    for c in out.columns:
        if c in LONG_TO_SHORT:
            ren2[c] = LONG_TO_SHORT[c]
        elif c in SHORT_TO_LONG:
            # already short
            ren2[c] = c
        else:
            # sometimes CDS prefixes, keep as-is
            ren2[c] = c
    out = out.rename(columns=ren2)
    return out


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    d = pd.to_datetime(df["date"])
    df["month"] = d.dt.month
    df["dayofyear"] = d.dt.dayofyear
    df["dayofweek"] = d.dt.dayofweek
    df["weekofyear"] = d.dt.isocalendar().week.astype(int)
    return df


def wind_speed(u: pd.Series, v: pd.Series) -> pd.Series:
    return np.sqrt(u.astype(float) ** 2 + v.astype(float) ** 2)


def wind_dir_deg(u: pd.Series, v: pd.Series) -> pd.Series:
    return (270.0 - np.degrees(np.arctan2(v.astype(float), u.astype(float)))) % 360.0


def rh_from_t_td_c(t_c: pd.Series, td_c: pd.Series) -> pd.Series:
    a, b = 17.625, 243.04
    es = 6.1094 * np.exp(a * t_c / (b + t_c))
    e = 6.1094 * np.exp(a * td_c / (b + td_c))
    return (100.0 * (e / es)).clip(0.0, 100.0)


def vpd_from_t_td_c(t_c: pd.Series, td_c: pd.Series) -> pd.Series:
    a, b = 17.625, 243.04
    es = 0.61094 * np.exp(a * t_c / (b + t_c))
    ea = 0.61094 * np.exp(a * td_c / (b + td_c))
    return (es - ea).clip(0.0)


def hourly_to_daily(dfh_raw: pd.DataFrame, area_id: str) -> pd.DataFrame:
    dfh = normalize_columns_to_short(dfh_raw)

    # find time column
    time_col = None
    for cand in ("time", "date_time", "datetime", "valid_time"):
        if cand in dfh.columns:
            time_col = cand
            break
    if time_col is None:
        raise ValueError(f"Missing time column. Columns: {list(dfh.columns)}")

    dfh[time_col] = pd.to_datetime(dfh[time_col])
    dfh["date"] = dfh[time_col].dt.normalize()
    dfh["area_id"] = str(area_id)

    # Build list of requested shorts that exist
    requested_shorts = [LONG_TO_SHORT[v] for v in VARS_LONG if v in LONG_TO_SHORT]
    vars_present = [v for v in requested_shorts if v in dfh.columns]

    if not vars_present:
        # hard diagnostic
        preview = list(dfh.columns)[:80]
        raise ValueError(
            "None of the requested variables were found in the downloaded file.\n"
            f"Requested (short): {requested_shorts[:40]}...\n"
            f"File columns (first 80): {preview}"
        )

    # aggregation map
    agg_map: Dict[str, str] = {}
    for v in vars_present:
        if v in CATEGORICAL_MODE:
            continue
        if v in DEPTH_M or v in ENERGY_J:
            agg_map[v] = "sum"
        else:
            agg_map[v] = "mean"

    # If agg_map still empty (only categorical present), handle separately
    base = (
        dfh[["area_id", "date"]]
        .drop_duplicates()
        .sort_values(["area_id", "date"])
        .reset_index(drop=True)
    )
    if agg_map:
        daily = dfh.groupby(["area_id", "date"], as_index=False).agg(agg_map)
    else:
        daily = base.copy()

    # categorical mode
    for v in vars_present:
        if v in CATEGORICAL_MODE:
            s = (
                dfh.groupby(["area_id", "date"])[v]
                .agg(
                    lambda x: (
                        pd.Series(x).mode().iloc[0]
                        if len(pd.Series(x).mode())
                        else np.nan
                    )
                )
                .reset_index(name=v)
            )
            daily = daily.merge(s, on=["area_id", "date"], how="left")

    # unit conversions
    for v in list(daily.columns):
        if v in TEMP_K:
            daily[v] = daily[v].astype(float) - 273.15
        elif v in PRESSURE_PA:
            daily[v] = daily[v].astype(float) / 100.0
        elif v in DEPTH_M:
            daily[v] = daily[v].astype(float) * 1000.0
        elif v in ENERGY_J:
            daily[v] = daily[v].astype(float) / 1e6

    # extra temp stats from hourly for key vars if present
    for v in ("t2m", "d2m", "sst", "skt"):
        if v in dfh.columns:
            g = dfh.groupby(["area_id", "date"])[v]
            tmp = pd.DataFrame(
                {
                    "area_id": g.mean().index.get_level_values(0),
                    "date": g.mean().index.get_level_values(1),
                    f"{v}_mean": (g.mean().values - 273.15),
                    f"{v}_max": (g.max().values - 273.15),
                    f"{v}_min": (g.min().values - 273.15),
                }
            )
            daily = daily.merge(tmp, on=["area_id", "date"], how="left")
            if v in daily.columns:
                daily = daily.drop(columns=[v])

    # wind derived
    if "u10" in dfh.columns and "v10" in dfh.columns:
        g = dfh.groupby(["area_id", "date"])
        u = g["u10"].mean()
        v = g["v10"].mean()
        ws = wind_speed(u, v)
        wd = wind_dir_deg(u, v)
        wdf = pd.DataFrame(
            {
                "area_id": ws.index.get_level_values(0),
                "date": ws.index.get_level_values(1),
                "ws10_mean": ws.values,
                "wd10_mean_deg": wd.values,
            }
        )
        wdf["wd10_sin"] = np.sin(np.deg2rad(wdf["wd10_mean_deg"]))
        wdf["wd10_cos"] = np.cos(np.deg2rad(wdf["wd10_mean_deg"]))
        daily = daily.merge(wdf, on=["area_id", "date"], how="left")

    # RH + VPD from hourly means
    if "t2m" in dfh.columns and "d2m" in dfh.columns:
        g = dfh.groupby(["area_id", "date"])
        t_c = g["t2m"].mean() - 273.15
        td_c = g["d2m"].mean() - 273.15
        rh = rh_from_t_td_c(t_c, td_c)
        vpd = vpd_from_t_td_c(t_c, td_c)
        extra = pd.DataFrame(
            {
                "area_id": rh.index.get_level_values(0),
                "date": rh.index.get_level_values(1),
                "rh2m_mean_pct": rh.values,
                "vpd2m_mean_kpa": vpd.values,
            }
        )
        daily = daily.merge(extra, on=["area_id", "date"], how="left")

    return daily.sort_values(["area_id", "date"]).reset_index(drop=True)


def main():
    areas = pd.read_csv(AREAS_INDEX_CSV)
    areas["area_id"] = areas["area_id"].astype(str)

    all_daily = []
    printed_cols = False

    for r in areas.itertuples(index=False):
        area_id = str(getattr(r, "area_id"))
        lat = float(getattr(r, "lat_c"))
        lon = float(getattr(r, "lon_c"))

        cache_zip = CACHE / f"era5_hourly_area_{area_id}.zip"
        retrieve_timeseries_zip(area_id, lat, lon, cache_zip)

        dfh = read_cds_timeseries(cache_zip)

        if not printed_cols:
            printed_cols = True
            print("CDS columns:", list(dfh.columns))

        dfd = hourly_to_daily(dfh, area_id=area_id)
        dfd = add_calendar_features(dfd)

        out_area = OUT_DIR / f"daily_area_{area_id}.csv"
        dfd.to_csv(out_area, index=False)
        all_daily.append(dfd)

    daily_all = pd.concat(all_daily, ignore_index=True)
    daily_all.to_csv(OUT_DIR / "daily_all_areas.csv", index=False)

    print("Wrote:", OUT_DIR / "daily_all_areas.csv")
    print("Cache:", CACHE_DIR)


if __name__ == "__main__":
    main()
