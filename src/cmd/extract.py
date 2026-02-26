import heapq
import json
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from dask.diagnostics import ProgressBar
from scipy import ndimage as ndi
from tqdm import tqdm
from src.utils.dirs import CACHE_DIR, DATA_DIR, ZARR_OUT
from src.utils.config import (
    CONNECTIVITY,
    EPS,
    K_AREAS,
    K_RANDOM_AREAS,
    MAG_STD,
    MASK_CLOSING_ITERS,
    MASK_OPENING_ITERS,
    PERSIST_L,
    PRUNE_AFTER_CAP_OPENING_ITERS,
    MAX_AREA_PIXELS,
    MIN_AREA_PIXELS,
    NUM_WORKERS,
    Q,
    RANDOM_MAX_TRIES,
    SEASON_MONTHS,
    SEED,
    RISK_PERCENTILE,
    SPATIAL_CHUNK,
    SPIKE_W,
    TIME_CHUNK_FOR_COMPUTE,
    W_F,
    W_K,
    W_M,
    W_P,
)

from shapely import vectorized

from src.utils.build import configure_dask, open_cube, infer_xy_dims
from src.utils.extract import (
    Area,
    get_lat_lon_1d,
    save_mask_npz,
    load_risk_cache,
    neighbors4,
    ocean_mask_from_chl_samples,
    region_grow_random_frontier,
    save_risk_cache,
    structure_from_connectivity,
    write_area_index,
    write_areas_geojson,
)


def cache_chla_and_risk(
    ds: xr.Dataset,
    risk: xr.DataArray,
    chl_var: str,
    dates: list[str | pd.Timestamp],
    cache_dir: Path,
) -> dict:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    chl = ds[chl_var]
    ydim, xdim = infer_xy_dims(chl)

    lat2d = lon2d = None
    for lat_name in ("lat", "latitude", "nav_lat"):
        if lat_name in ds:
            lat2d = ds[lat_name]
            break
    for lon_name in ("lon", "longitude", "nav_lon"):
        if lon_name in ds:
            lon2d = ds[lon_name]
            break

    lat1d, lon1d = get_lat_lon_1d(ds)

    lat2d_np = lon2d_np = None
    if lat2d is not None and lon2d is not None:
        try:
            lat2d_np = np.asarray(lat2d.transpose(ydim, xdim).values, np.float32)
            lon2d_np = np.asarray(lon2d.transpose(ydim, xdim).values, np.float32)
        except Exception:
            lat2d_np = lon2d_np = None

    risk_2d = np.asarray(risk.values, dtype=np.float32)
    np.savez_compressed(
        cache_dir / "risk.npz",
        values=risk_2d,
        lat1d=np.asarray(lat1d, dtype=np.float32),
        lon1d=np.asarray(lon1d, dtype=np.float32),
        lat2d=lat2d_np if lat2d_np is not None else np.asarray([], np.float32),
        lon2d=lon2d_np if lon2d_np is not None else np.asarray([], np.float32),
    )

    saved = []
    for d in dates:
        t = pd.to_datetime(d)
        snap = chl.sel(time=t, method="nearest").compute()
        t_used = pd.to_datetime(snap["time"].values).strftime("%Y-%m-%d")
        vals = np.asarray(snap.values, dtype=np.float32)

        np.savez_compressed(
            cache_dir / f"chla_{t_used}.npz",
            values=vals,
            lat1d=np.asarray(lat1d, dtype=np.float32),
            lon1d=np.asarray(lon1d, dtype=np.float32),
            lat2d=lat2d_np if lat2d_np is not None else np.asarray([], np.float32),
            lon2d=lon2d_np if lon2d_np is not None else np.asarray([], np.float32),
            date=t_used,
            var=chl_var,
        )
        saved.append(t_used)

    meta = {
        "chl_var": chl_var,
        "ydim": ydim,
        "xdim": xdim,
        "dates_saved": saved,
        "files": {"risk": "risk.npz", "chla": [f"chla_{d}.npz" for d in saved]},
    }
    (cache_dir / "meta.json").write_text(pd.Series(meta).to_json(), encoding="utf-8")
    return meta


def compute_risk_raster(ds: xr.Dataset) -> tuple[xr.DataArray, str, str, str]:
    chl_var = list(ds.data_vars)[0]
    chl = ds[chl_var]
    ydim, xdim = infer_xy_dims(chl)

    print(
        f"Cube: time={chl.sizes['time']}  {ydim}={chl.sizes[ydim]}  {xdim}={chl.sizes[xdim]}",
        flush=True,
    )
    print(f"Dask threads: num_workers={NUM_WORKERS}", flush=True)

    chl = chl.chunk(
        {"time": TIME_CHUNK_FOR_COMPUTE, ydim: SPATIAL_CHUNK, xdim: SPATIAL_CHUNK}
    )

    # valid pixels: any finite at any time
    valid = xr.apply_ufunc(np.isfinite, chl, dask="allowed", output_dtypes=[bool]).any(
        "time"
    )

    # --- basin_id raster (cached) ---
    lat1d, lon1d = get_lat_lon_1d(ds)
    Lon, Lat = np.meshgrid(lon1d, lat1d)  # (lat, lon)

    mask_dir = CACHE_DIR / "helcom_masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    basin_id_path = mask_dir / "basin_id.npz"

    if basin_id_path.exists():
        z = np.load(basin_id_path, allow_pickle=True)
        basin_id = z["basin_id"].astype(np.int16)  # shape (lat, lon)
        basin_names = z["basin_names"].tolist()
    else:
        basins_gj = json.loads(
            (CACHE_DIR / "helcom_basins.geojson").read_text(encoding="utf-8")
        )
        gdf = gpd.GeoDataFrame.from_features(basins_gj["features"], crs="EPSG:4326")
        basin_names = sorted(gdf["level_2"].dropna().unique().tolist())

        basin_id = np.zeros(Lat.shape, dtype=np.int16)  # 0 = outside
        for i, name in enumerate(basin_names, start=1):
            poly = gdf.loc[gdf["level_2"] == name, "geometry"].iloc[0]
            basin_id[vectorized.contains(poly, Lon, Lat)] = i

        np.savez_compressed(
            basin_id_path,
            basin_id=basin_id,
            basin_names=np.asarray(basin_names, dtype=object),
        )

    basin_id_da = xr.DataArray(
        basin_id,
        dims=(ydim, xdim),
        coords={ydim: ds[ydim], xdim: ds[xdim]},
        name="basin_id",
    )

    tau_cache_path = (
        mask_dir
        / f"tau_basin_q{int(Q*100):02d}_m{''.join(map(str, SEASON_MONTHS))}.npz"
    )

    if tau_cache_path.exists():
        z = np.load(tau_cache_path, allow_pickle=True)
        tau_arr = z["tau_arr"].astype(np.float32)
    else:
        t = pd.to_datetime(ds["time"].values)
        season = np.isin(t.month, SEASON_MONTHS)
        chl_season = chl.isel(time=season)

        # stack spatial dims explicitly so groupby is predictable
        chl_st = chl_season.stack(p=(ydim, xdim))  # dims: (time, p)
        bid_st = basin_id_da.stack(p=(ydim, xdim))  # dims: (p,)

        # basin mean time series in ONE pass
        basin_ts = chl_st.groupby(bid_st).mean(
            dim="p", skipna=True
        )  # dims: (basin_id, time)

        # threshold per basin id (quantile over time)
        tau_by_group = basin_ts.quantile(
            Q, dim="time", skipna=True
        ).compute()  # dims: (basin_id,)

        max_id = int(basin_id.max())
        tau_arr = np.full(max_id + 1, np.nan, dtype=np.float32)

        gids = tau_by_group[bid_st.name].values.astype(int)  # group ids
        gvals = tau_by_group.values.astype(np.float32)
        for gid, val in zip(gids, gvals):
            tau_arr[int(gid)] = float(val)

        np.savez_compressed(tau_cache_path, tau_arr=tau_arr)

    tau_map = xr.DataArray(
        tau_arr[basin_id],
        dims=(ydim, xdim),
        coords={ydim: ds[ydim], xdim: ds[xdim]},
    ).where(valid)

    print("Computing fast composite components (mu/sd, F, P, K)...", flush=True)

    # per-pixel mean/std over time
    mu_t = chl.mean("time", skipna=True)
    sd_t = chl.std("time", skipna=True)

    # magnitude proxy
    M = (mu_t + MAG_STD * sd_t).where(valid)

    # basin-based exceedance (no per-pixel tau)
    exceed = chl > tau_map
    F = exceed.mean("time", skipna=True).where(valid)

    run = exceed.rolling(time=PERSIST_L, min_periods=PERSIST_L).sum() == PERSIST_L
    P = run.mean("time", skipna=True).where(valid)

    baseline = chl.rolling(time=SPIKE_W, min_periods=SPIKE_W).mean()
    d = (chl - baseline).where(chl.notnull() & baseline.notnull())
    d = d.where(d > 0, 0.0)
    K = d.mean("time", skipna=True).where(valid)

    # stable chunks for spatial reductions
    M = M.chunk({ydim: SPATIAL_CHUNK, xdim: SPATIAL_CHUNK})
    F = F.chunk({ydim: SPATIAL_CHUNK, xdim: SPATIAL_CHUNK})
    P = P.chunk({ydim: SPATIAL_CHUNK, xdim: SPATIAL_CHUNK})
    K = K.chunk({ydim: SPATIAL_CHUNK, xdim: SPATIAL_CHUNK})

    def one_sided_zpix(X: xr.DataArray) -> xr.DataArray:
        Xv = X.where(valid)
        mu = Xv.mean(dim=(ydim, xdim), skipna=True)
        sd = Xv.std(dim=(ydim, xdim), skipna=True)
        Z = (X - mu) / (sd + EPS)
        return Z.where(Z > 0, 0.0)

    print("Normalizing across pixels (one-sided mean/std)...", flush=True)
    Mp = one_sided_zpix(M)
    Fp = one_sided_zpix(F)
    Pp = one_sided_zpix(P)
    Kp = one_sided_zpix(K)

    risk_lazy = (W_M * Mp + W_F * Fp + W_P * Pp + W_K * Kp).fillna(0.0)

    print("Computing composite risk raster (heavy step)...", flush=True)
    with ProgressBar():
        risk = risk_lazy.compute()

    print("Composite risk raster computed.", flush=True)
    return risk, chl_var, ydim, xdim


def cap_components_by_risk_coherent(
    mask: np.ndarray,
    risk_np: np.ndarray,
    max_pixels: int,
    structure: np.ndarray,
) -> np.ndarray:
    labels, nlab = ndi.label(mask, structure=structure)
    if nlab == 0:
        return mask

    h, w = mask.shape
    out = mask.copy()

    for li in range(1, nlab + 1):
        comp = labels == li
        ys, xs = np.where(comp)
        cnt = ys.size
        if cnt <= max_pixels:
            continue

        vals = risk_np[ys, xs]
        best = int(np.argmax(vals))
        sy, sx = int(ys[best]), int(xs[best])

        kept = np.zeros_like(comp, dtype=bool)
        kept[sy, sx] = True

        seen = np.zeros_like(comp, dtype=bool)
        seen[sy, sx] = True

        heap: list[tuple[float, int, int]] = []

        def push_neighbors(y: int, x: int) -> None:
            for ny, nx in neighbors4(h, w, y, x):
                if not comp[ny, nx]:
                    continue
                if seen[ny, nx]:
                    continue
                seen[ny, nx] = True
                heapq.heappush(heap, (-float(risk_np[ny, nx]), ny, nx))

        push_neighbors(sy, sx)

        kept_count = 1
        while heap and kept_count < max_pixels:
            _, y, x = heapq.heappop(heap)
            if kept[y, x]:
                continue
            kept[y, x] = True
            kept_count += 1
            push_neighbors(y, x)

        out[comp & (~kept)] = False

    return out


def label_areas_from_risk(
    risk: xr.DataArray,
    ds: xr.Dataset,
    ydim: str,
    xdim: str,
) -> tuple[list[Area], np.ndarray, np.ndarray]:
    risk_np = np.asarray(risk.values, dtype=np.float32)

    valid = np.isfinite(risk_np)
    thr = np.nanpercentile(risk_np[valid], RISK_PERCENTILE)
    mask0 = valid & (risk_np >= thr)
    save_mask_npz(
        ds, mask0, "mask_00_threshold", thr=thr, risk_percentile=RISK_PERCENTILE
    )

    structure = structure_from_connectivity()

    mask = mask0
    if MASK_CLOSING_ITERS > 0:
        mask = ndi.binary_closing(
            mask, structure=structure, iterations=MASK_CLOSING_ITERS
        )
        save_mask_npz(
            ds,
            mask,
            "mask_01_after_closing",
            closing_iters=MASK_CLOSING_ITERS,
            connectivity=CONNECTIVITY,
        )

    if MASK_OPENING_ITERS > 0:
        mask = ndi.binary_opening(
            mask, structure=structure, iterations=MASK_OPENING_ITERS
        )
        save_mask_npz(
            ds,
            mask,
            "mask_02_after_opening",
            opening_iters=MASK_OPENING_ITERS,
            connectivity=CONNECTIVITY,
        )

    if MAX_AREA_PIXELS and MAX_AREA_PIXELS > 0:
        mask = cap_components_by_risk_coherent(
            mask, risk_np, MAX_AREA_PIXELS, structure
        )
        save_mask_npz(
            ds, mask, "mask_03_after_size_cap", max_area_pixels=MAX_AREA_PIXELS
        )

        if PRUNE_AFTER_CAP_OPENING_ITERS > 0:
            mask = ndi.binary_opening(
                mask, structure=structure, iterations=PRUNE_AFTER_CAP_OPENING_ITERS
            )
            save_mask_npz(
                ds,
                mask,
                "mask_04_after_prune",
                prune_opening_iters=PRUNE_AFTER_CAP_OPENING_ITERS,
                connectivity=CONNECTIVITY,
            )

    labels, nlab = ndi.label(mask, structure=structure)
    if nlab == 0:
        raise RuntimeError("No areas found. Lower RISK_PERCENTILE or check data.")

    lat1d, lon1d = get_lat_lon_1d(ds)
    np.savez_compressed(
        CACHE_DIR / "labels" / "labels_04_hotspots.npz",
        labels=labels.astype(np.int32),
        lat1d=np.asarray(lat1d, np.float32),
        lon1d=np.asarray(lon1d, np.float32),
    )
    print(
        f"Wrote labels snapshot: {CACHE_DIR / "labels" / 'labels_04_hotspots.npz'}",
        flush=True,
    )

    risk_sum_by_label = ndi.sum(risk_np, labels=labels, index=np.arange(1, nlab + 1))
    pix_count_by_label = ndi.sum(
        mask.astype(np.int32), labels=labels, index=np.arange(1, nlab + 1)
    )
    slices = ndi.find_objects(labels)

    cand: list[Area] = []
    for li, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        pix_count = int(pix_count_by_label[li - 1])
        if pix_count < MIN_AREA_PIXELS:
            continue

        y_slice, x_slice = slc
        y_min, y_max = int(y_slice.start), int(y_slice.stop - 1)
        x_min, x_max = int(x_slice.start), int(x_slice.stop - 1)

        rs = float(risk_sum_by_label[li - 1])
        rm = rs / max(pix_count, 1)

        lat_min = float(np.nanmin(lat1d[y_min : y_max + 1]))
        lat_max = float(np.nanmax(lat1d[y_min : y_max + 1]))
        lon_min = float(np.nanmin(lon1d[x_min : x_max + 1]))
        lon_max = float(np.nanmax(lon1d[x_min : x_max + 1]))

        cy, cx = ndi.center_of_mass(mask.astype(np.float32), labels=labels, index=li)
        cyi = int(np.clip(round(cy), 0, len(lat1d) - 1))
        cxi = int(np.clip(round(cx), 0, len(lon1d) - 1))
        lat_c = float(lat1d[cyi])
        lon_c = float(lon1d[cxi])

        cand.append(
            Area(
                area_id=0,
                label_id=li,
                pixel_count=pix_count,
                risk_sum=rs,
                risk_mean=rm,
                y_min=y_min,
                y_max=y_max,
                x_min=x_min,
                x_max=x_max,
                lat_min=lat_min,
                lat_max=lat_max,
                lon_min=lon_min,
                lon_max=lon_max,
                lat_c=lat_c,
                lon_c=lon_c,
            )
        )

    if not cand:
        raise RuntimeError(
            "Areas exist but all were filtered out by MIN_AREA_PIXELS. Lower MIN_AREA_PIXELS."
        )

    cand.sort(key=lambda a: a.risk_sum, reverse=True)
    kept = cand[:K_AREAS]
    for i, a in enumerate(kept, start=1):
        a.area_id = i

    hot_mask = labels > 0
    return kept, labels, hot_mask


def select_random_areas(
    ds: xr.Dataset,
    chl_var: str,
    risk: xr.DataArray,
    hotspot_sizes: list[int],
) -> tuple[list[Area], np.ndarray]:
    """
    Unbiased random baseline areas:
    - sample random centroid uniformly in lon/lat bounding box of the grid
    - snap to nearest grid cell
    - accept only if it's ocean (finite CHL over sampled times)
    - DO NOT avoid hotspots and DO NOT enforce separation and DO NOT prevent overlap
    - create a random connected blob (4-neighbor) of random target size
    - risk is computed only for reporting
    """
    ydim, xdim = infer_xy_dims(ds[chl_var])
    h, w = int(ds.sizes[ydim]), int(ds.sizes[xdim])

    lat1d, lon1d = get_lat_lon_1d(ds)
    risk_np = np.asarray(risk.values, np.float32)

    print("Building ocean mask (CHL finiteness over sampled times)...", flush=True)
    ocean = ocean_mask_from_chl_samples(ds, chl_var, ydim, xdim, n_samples=24)

    # blob size range
    if hotspot_sizes:
        lo = int(np.min(hotspot_sizes))
        hi = int(np.max(hotspot_sizes))
    else:
        lo = int(MIN_AREA_PIXELS)
        hi = int(MAX_AREA_PIXELS if MAX_AREA_PIXELS > 0 else max(MIN_AREA_PIXELS, 5000))

    lo = max(lo, int(MIN_AREA_PIXELS))
    if MAX_AREA_PIXELS and MAX_AREA_PIXELS > 0:
        hi = min(hi, int(MAX_AREA_PIXELS))
    hi = max(hi, lo)

    # lon/lat bounds (entire coordinate system)
    lat_lo = float(min(lat1d[0], lat1d[-1]))
    lat_hi = float(max(lat1d[0], lat1d[-1]))
    lon_lo = float(min(lon1d[0], lon1d[-1]))
    lon_hi = float(max(lon1d[0], lon1d[-1]))

    rng = np.random.default_rng(SEED)

    def nearest_index_1d(arr: np.ndarray, val: float) -> int:
        # handles ascending/descending arrays
        if arr[0] <= arr[-1]:
            j = int(np.searchsorted(arr, val))
            j = max(0, min(j, len(arr) - 1))
            if 0 < j < len(arr) and abs(arr[j] - val) > abs(arr[j - 1] - val):
                j -= 1
            return j
        arr_rev = arr[::-1]
        j = int(np.searchsorted(arr_rev, val))
        j = max(0, min(j, len(arr_rev) - 1))
        if 0 < j < len(arr_rev) and abs(arr_rev[j] - val) > abs(arr_rev[j - 1] - val):
            j -= 1
        return len(arr) - 1 - j

    labels_rand = np.zeros((h, w), dtype=np.int32)
    areas: list[Area] = []

    for i in range(K_RANDOM_AREAS):
        target = int(rng.integers(lo, hi + 1))

        # unbiased centroid sampling: uniform lon/lat; accept only if ocean pixel
        for _ in range(RANDOM_MAX_TRIES):
            lon_c = float(rng.uniform(lon_lo, lon_hi))
            lat_c = float(rng.uniform(lat_lo, lat_hi))

            sy = nearest_index_1d(lat1d, lat_c)
            sx = nearest_index_1d(lon1d, lon_c)

            if ocean[sy, sx]:
                break
        else:
            raise RuntimeError(
                "Failed to sample an ocean centroid. Increase RANDOM_MAX_TRIES."
            )

        region = region_grow_random_frontier(ocean, sy, sx, target, rng)
        if region is None:
            raise RuntimeError(
                f"Failed to grow random blob {i+1} from ocean centroid. "
                f"Increase RANDOM_MAX_TRIES or lower blob size."
            )

        # NOTE: no overlap prevention; last write wins in labels_rand
        labels_rand[region] = i + 1

        save_mask_npz(
            ds,
            region,
            f"random_mask_{i+1:02d}",
            target_pixels=target,
            centroid_y=sy,
            centroid_x=sx,
        )

        yy, xx = np.where(region)
        pc = int(yy.size)

        y_min, y_max = int(yy.min()), int(yy.max())
        x_min, x_max = int(xx.min()), int(xx.max())

        lat_min = float(np.nanmin(lat1d[y_min : y_max + 1]))
        lat_max = float(np.nanmax(lat1d[y_min : y_max + 1]))
        lon_min = float(np.nanmin(lon1d[x_min : x_max + 1]))
        lon_max = float(np.nanmax(lon1d[x_min : x_max + 1]))

        lat_c = float(lat1d[sy])
        lon_c = float(lon1d[sx])

        # risk stats for reporting only
        rs = float(np.nansum(risk_np[region]))
        rm = float(np.nanmean(risk_np[region]))

        areas.append(
            Area(
                area_id=K_AREAS + (i + 1),
                label_id=K_AREAS + (i + 1),  # remapped later into labels_all
                pixel_count=pc,
                risk_sum=rs,
                risk_mean=rm,
                y_min=y_min,
                y_max=y_max,
                x_min=x_min,
                x_max=x_max,
                lat_min=lat_min,
                lat_max=lat_max,
                lon_min=lon_min,
                lon_max=lon_max,
                lat_c=lat_c,
                lon_c=lon_c,
            )
        )

    np.savez_compressed(
        CACHE_DIR / "labels" / "labels_random.npz",
        labels=labels_rand.astype(np.int32),
        lat1d=np.asarray(lat1d, np.float32),
        lon1d=np.asarray(lon1d, np.float32),
    )
    print(
        f"Wrote labels snapshot: {CACHE_DIR / 'labels' / 'labels_random.npz'}",
        flush=True,
    )

    return areas, labels_rand


def export_area_timeseries(
    ds: xr.Dataset,
    chl_var: str,
    ydim: str,
    xdim: str,
    labels: np.ndarray,
    areas: list[Area],
    out_dir: Path,
) -> None:
    times = pd.to_datetime(ds["time"].values).normalize()
    chl = ds[chl_var].chunk(
        {"time": TIME_CHUNK_FOR_COMPUTE, ydim: SPATIAL_CHUNK, xdim: SPATIAL_CHUNK}
    )

    out_dir.mkdir(parents=True, exist_ok=True)

    it = tqdm(
        areas,
        desc="Exporting area time series",
        unit="area",
        dynamic_ncols=True,
        ascii=True,
    )

    for a in it:
        area_mask_np = labels == a.label_id
        area_mask = xr.DataArray(
            area_mask_np, dims=(ydim, xdim), coords={ydim: ds[ydim], xdim: ds[xdim]}
        )
        x = chl.where(area_mask)
        mean_lazy = x.mean(dim=(ydim, xdim), skipna=True)

        with ProgressBar():
            mean_v = mean_lazy.compute().values

        df = pd.DataFrame(
            {
                "date": times,
                "area_id": np.full(len(times), a.area_id, dtype=np.int32),
                "chla_mean": mean_v,
            }
        )

        out_path = out_dir / f"area_{a.area_id:02d}.csv"
        df.to_csv(out_path, index=False)
        print(f"Wrote {out_path}", flush=True)


def main() -> None:
    configure_dask()
    print("Opening Zarr cube...", flush=True)
    ds = open_cube(ZARR_OUT)
    try:
        chl_var = list(ds.data_vars)[0]
        chl = ds[chl_var]
        ydim, xdim = infer_xy_dims(chl)

        risk = load_risk_cache(ds, ydim, xdim)
        if risk is None:
            risk, chl_var, ydim, xdim = compute_risk_raster(ds)
            save_risk_cache(risk)

        # keep cache outputs for plotting/inspection (DO NOT change location)
        DATES = ["2021-08-15", "2022-08-15", "2023-08-15", "2024-08-15"]
        cache_chla_and_risk(ds, risk, chl_var, DATES, CACHE_DIR / "risk")
        print(
            f"Cached risk + {len(DATES)} chla snapshots to: {CACHE_DIR / "risk"}",
            flush=True,
        )

        print(
            "Extracting hotspot areas (structural filters + connected components)...",
            flush=True,
        )
        hot_areas, labels_hot, hot_mask = label_areas_from_risk(risk, ds, ydim, xdim)

        print(
            "Selecting random baseline areas (ocean-only, random size, connected blob)...",
            flush=True,
        )
        hot_sizes = (
            [a.pixel_count for a in hot_areas] if hot_areas else [MIN_AREA_PIXELS]
        )
        rnd_areas, labels_rnd = select_random_areas(ds, chl_var, risk, hot_sizes)

        # combined labels (DO NOT change location)
        labels_all = labels_hot.astype(np.int32).copy()
        next_label = int(labels_all.max()) + 1
        for i in range(1, int(labels_rnd.max()) + 1):
            m = labels_rnd == i
            if not m.any():
                continue
            labels_all[m] = next_label
            rnd_areas[i - 1].label_id = next_label
            next_label += 1

        np.savez_compressed(
            CACHE_DIR / "labels" / "labels_all.npz",
            labels=labels_all.astype(np.int32),
            lat1d=np.asarray(get_lat_lon_1d(ds)[0], np.float32),
            lon1d=np.asarray(get_lat_lon_1d(ds)[1], np.float32),
        )
        print(
            f"Wrote labels snapshot: {CACHE_DIR / "labels" / 'labels_all.npz'}",
            flush=True,
        )

        all_areas = hot_areas + rnd_areas

        print("Selected areas:", flush=True)
        for a in all_areas:
            print(
                f"  area_id={a.area_id} label_id={a.label_id} pixels={a.pixel_count} risk_sum={a.risk_sum:.6g} "
                f"bbox=({a.lat_min:.3f},{a.lon_min:.3f})-({a.lat_max:.3f},{a.lon_max:.3f})",
                flush=True,
            )

        # DO NOT change output locations
        write_areas_geojson(all_areas, labels_all, ds, DATA_DIR / "areas.geojson")
        write_area_index(all_areas, DATA_DIR / "areas_index.csv")

        ts_dir = DATA_DIR / "raw"
        export_area_timeseries(ds, chl_var, ydim, xdim, labels_all, all_areas, ts_dir)

        print("Done.", flush=True)
    finally:
        ds.close()
