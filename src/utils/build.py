import time
from pathlib import Path
import dask
import pandas as pd
import xarray as xr

from src.utils.config import CHL_CANDIDATES, DATE_RE, FORCE_CHL_VAR, NUM_WORKERS


def configure_dask() -> None:
    dask.config.set(scheduler="threads")
    dask.config.set(num_workers=NUM_WORKERS)


def time_from_filename(p: Path) -> pd.Timestamp:
    m = DATE_RE.search(p.name)
    if not m:
        raise RuntimeError(f"No YYYYMMDD in filename: {p.name}")
    return pd.to_datetime(m.group(1), format="%Y%m%d").normalize()


def pick_chl_var(ds: xr.Dataset) -> str:
    if FORCE_CHL_VAR is not None:
        if FORCE_CHL_VAR in ds.data_vars:
            return FORCE_CHL_VAR
        raise RuntimeError(
            f"FORCE_CHL_VAR='{FORCE_CHL_VAR}' not found. data_vars={list(ds.data_vars)}"
        )

    for v in CHL_CANDIDATES:
        if v in ds.data_vars:
            return v

    for v in ds.data_vars:
        sn = str(ds[v].attrs.get("standard_name", "")).lower()
        ln = str(ds[v].attrs.get("long_name", "")).lower()
        if (
            ("chlorophyll" in sn)
            or ("chlorophyll" in ln)
            or ("chla" in ln)
            or (sn == "chl")
        ):
            return v

    raise RuntimeError(f"No chlorophyll variable found. data_vars={list(ds.data_vars)}")


def infer_xy_dims(da: xr.DataArray) -> tuple[str, str]:
    dims = [d for d in da.dims if "time" not in d.lower()]
    if len(dims) < 2:
        raise RuntimeError(f"Cannot infer spatial dims from {da.dims}")
    return dims[-2], dims[-1]


def recursive_delete_partials(zarr_out: Path) -> None:
    if not zarr_out.exists():
        return
    for p in zarr_out.rglob("*.partial"):
        try:
            p.unlink()
        except Exception:
            pass


def open_zarr_time_set(zarr_out: Path) -> set[pd.Timestamp]:
    ds0 = xr.open_zarr(zarr_out, consolidated=False)
    try:
        if "time" not in ds0.coords and "time" not in ds0.dims:
            return set()
        tvals = pd.to_datetime(ds0["time"].values).normalize()
        return set(pd.to_datetime(tvals))
    finally:
        ds0.close()


def open_one_as_single_time_ds(path: Path) -> xr.Dataset:
    with xr.open_dataset(path, engine="netcdf4", decode_times=True) as src:
        chl_var = pick_chl_var(src)
        ds = src[[chl_var]].load()

    t = time_from_filename(path)
    if "time" in ds.dims:
        ds = ds.isel(time=0).expand_dims(time=[t])
    else:
        ds = ds.expand_dims(time=[t])

    ds.attrs = {}
    ds[chl_var].attrs = ds[chl_var].attrs or {}
    return ds


def to_zarr_retry(
    ds: xr.Dataset,
    zarr_out: Path,
    mode: str,
    append_dim: str | None,
    retries: int = 20,
) -> None:
    last = None
    for i in range(retries):
        try:
            ds.to_zarr(
                zarr_out,
                mode=mode,
                append_dim=append_dim,
                zarr_format=3,
                consolidated=False,
            )
            return
        except PermissionError as e:
            last = e
        except OSError as e:
            if ("WinError 5" in str(e)) or ("Access is denied" in str(e)):
                last = e
            else:
                raise
        time.sleep(0.4 + 0.2 * i)
    raise RuntimeError(f"to_zarr failed after retries. Last error: {last}") from last


def consolidate_metadata_once(zarr_out: Path) -> None:
    import zarr as zarr_pkg

    print("Consolidating Zarr metadata (one-time, after build)...", flush=True)
    zarr_pkg.consolidate_metadata(str(zarr_out))
    print("Metadata consolidated.", flush=True)


def open_cube(zarr_out: Path) -> xr.Dataset:
    return xr.open_zarr(zarr_out, consolidated=False).sortby("time")
