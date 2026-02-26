from dataclasses import dataclass
import json
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
import xarray as xr
from dask.diagnostics import ProgressBar
from skimage import measure as sk_measure
from dataclasses import dataclass
import geopandas as gpd
import shapely

from src.utils.config import (
    CONNECTIVITY,
    EPS,
    MAG_STD,
    PERSIST_L,
    SPATIAL_CHUNK,
    SPIKE_W,
    TIME_CHUNK_FOR_COMPUTE,
    W_F,
    W_K,
    W_M,
    W_P,
)
from src.utils.dirs import RISK_CACHE_FILE, RISK_CACHE_META, CACHE_DIR


@dataclass
class Area:
    area_id: int
    label_id: int
    pixel_count: int
    risk_sum: float
    risk_mean: float
    y_min: int
    y_max: int
    x_min: int
    x_max: int
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    lat_c: float
    lon_c: float


def structure_from_connectivity() -> np.ndarray:
    # CONNECTIVITY==1 => 4-neighbor, else 8-neighbor
    if CONNECTIVITY == 1:
        return np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    return np.ones((3, 3), dtype=np.uint8)


def neighbors4(h: int, w: int, y: int, x: int):
    if y > 0:
        yield y - 1, x
    if y + 1 < h:
        yield y + 1, x
    if x > 0:
        yield y, x - 1
    if x + 1 < w:
        yield y, x + 1


def load_risk_cache(ds: xr.Dataset, ydim: str, xdim: str) -> Optional[xr.DataArray]:
    if not (RISK_CACHE_FILE.exists() and RISK_CACHE_META.exists()):
        return None
    try:
        npz = np.load(RISK_CACHE_FILE)
        risk_np = np.asarray(npz["values"], dtype=np.float32)
        if risk_np.shape != (ds.sizes[ydim], ds.sizes[xdim]):
            print("Risk cache shape mismatch; ignoring cache.", flush=True)
            return None
        risk = xr.DataArray(
            risk_np, dims=(ydim, xdim), coords={ydim: ds[ydim], xdim: ds[xdim]}
        )
        print(f"Loaded risk cache: {RISK_CACHE_FILE}", flush=True)
        return risk
    except Exception as e:
        print(f"Risk cache exists but failed to load ({e}); recomputing.", flush=True)
        return None


def save_risk_cache(risk: xr.DataArray) -> None:
    risk_np = np.asarray(risk.values, dtype=np.float32)
    np.savez_compressed(RISK_CACHE_FILE, values=risk_np)

    # NOTE: "risk" now represents a composite severity raster derived from CHL only,
    # using fast mean/std thresholds and one-sided pixel-normalization.
    meta = {
        "method": "chl_severity_composite_fast",
        "components": {
            "threshold_type": "mu_plus_k_sigma",
            "mag_std": MAG_STD,  # M   = mu_t + mag_std * sd_t
            "persist_L": PERSIST_L,  # consecutive samples
            "spike_w": SPIKE_W,  # rolling-mean window
            "spike_baseline": "rolling_mean",
            "pixel_norm": "one_sided_zscore",  # clamp negatives to 0
        },
        "weights": {
            "w_M": W_M,
            "w_F": W_F,
            "w_P": W_P,
            "w_K": W_K,
        },
        "time_chunk": int(TIME_CHUNK_FOR_COMPUTE),
        "spatial_chunk": int(SPATIAL_CHUNK),
        "eps": float(EPS),
    }

    RISK_CACHE_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote risk cache: {RISK_CACHE_FILE}", flush=True)


def ocean_mask_from_chl_samples(
    ds: xr.Dataset,
    chl_var: str,
    ydim: str,
    xdim: str,
    n_samples: int = 24,
) -> np.ndarray:
    chl = ds[chl_var]
    h, w = int(ds.sizes[ydim]), int(ds.sizes[xdim])
    t = int(ds.sizes["time"])
    ns = int(min(max(1, n_samples), t))

    # evenly spaced time indices
    idx = np.linspace(0, t - 1, ns, dtype=int)

    # load only sampled times; then ocean = any finite over sampled time
    with ProgressBar():
        block = chl.isel(time=idx).compute().values  # (ns, h, w)
    ocean = np.any(np.isfinite(block), axis=0)
    ocean = ocean.reshape(h, w).astype(bool)
    return ocean


def region_grow_random_frontier(
    allowed: np.ndarray,
    seed_y: int,
    seed_x: int,
    target: int,
    rng: np.random.Generator,
) -> Optional[np.ndarray]:
    """
    Connected random blob using ONLY allowed mask.
    4-neighbor. Shape is stochastic (random frontier expansion).
    """
    h, w = allowed.shape
    if not allowed[seed_y, seed_x]:
        return None
    if target <= 1:
        region = np.zeros_like(allowed, dtype=bool)
        region[seed_y, seed_x] = True
        return region

    region = np.zeros_like(allowed, dtype=bool)
    region[seed_y, seed_x] = True

    seen = np.zeros_like(allowed, dtype=bool)
    seen[seed_y, seed_x] = True

    frontier: list[tuple[int, int]] = [(seed_y, seed_x)]
    count = 1

    while frontier and count < target:
        idx = int(rng.integers(0, len(frontier)))
        y, x = frontier[idx]

        nbrs = list(neighbors4(h, w, y, x))
        rng.shuffle(nbrs)

        added = False
        for ny, nx in nbrs:
            if not allowed[ny, nx]:
                continue
            if seen[ny, nx]:
                continue
            seen[ny, nx] = True
            region[ny, nx] = True
            frontier.append((ny, nx))
            count += 1
            added = True
            if count >= target:
                break

        if not added:
            frontier[idx] = frontier[-1]
            frontier.pop()

    if count < target:
        return None
    return region


def bbox_polygon(area: Area) -> list[list[float]]:
    return [
        [area.lon_min, area.lat_min],
        [area.lon_max, area.lat_min],
        [area.lon_max, area.lat_max],
        [area.lon_min, area.lat_max],
        [area.lon_min, area.lat_min],
    ]


def contour_polygon_from_label(
    labels: np.ndarray,
    target_label: int,
    lat1d: np.ndarray,
    lon1d: np.ndarray,
) -> Optional[list[list[float]]]:
    m = (labels == target_label).astype(np.uint8)
    if m.sum() == 0:
        return None
    contours = sk_measure.find_contours(m, level=0.5)
    if not contours:
        return None
    c = max(contours, key=lambda x: x.shape[0])
    pts: list[list[float]] = []
    for r, c_ in c:
        yi = int(np.clip(round(r), 0, len(lat1d) - 1))
        xi = int(np.clip(round(c_), 0, len(lon1d) - 1))
        pts.append([float(lon1d[xi]), float(lat1d[yi])])
    if pts and pts[0] != pts[-1]:
        pts.append(pts[0])
    return pts if len(pts) >= 4 else None


def write_areas_geojson(
    areas: list[Area], labels: np.ndarray, ds: xr.Dataset, out_path: Path
) -> None:
    lat1d, lon1d = get_lat_lon_1d(ds)
    feats = []
    for a in areas:
        poly = contour_polygon_from_label(
            labels, a.label_id, lat1d, lon1d
        ) or bbox_polygon(a)
        feats.append(
            {
                "type": "Feature",
                "properties": {
                    "area_id": a.area_id,
                    "label_id": a.label_id,
                    "pixel_count": a.pixel_count,
                    "risk_sum": a.risk_sum,
                    "risk_mean": a.risk_mean,
                    "lat_c": a.lat_c,
                    "lon_c": a.lon_c,
                    "lat_min": a.lat_min,
                    "lat_max": a.lat_max,
                    "lon_min": a.lon_min,
                    "lon_max": a.lon_max,
                    "y_min": a.y_min,
                    "y_max": a.y_max,
                    "x_min": a.x_min,
                    "x_max": a.x_max,
                },
                "geometry": {"type": "Polygon", "coordinates": [poly]},
            }
        )
    out_path.write_text(
        json.dumps({"type": "FeatureCollection", "features": feats}, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote GeoJSON: {out_path}", flush=True)


def write_area_index(areas: list[Area], out_path: Path) -> None:
    df = pd.DataFrame(
        [
            {
                "area_id": a.area_id,
                "label_id": a.label_id,
                "pixel_count": a.pixel_count,
                "risk_sum": a.risk_sum,
                "risk_mean": a.risk_mean,
                "lat_c": a.lat_c,
                "lon_c": a.lon_c,
                "lat_min": a.lat_min,
                "lat_max": a.lat_max,
                "lon_min": a.lon_min,
                "lon_max": a.lon_max,
                "y_min": a.y_min,
                "y_max": a.y_max,
                "x_min": a.x_min,
                "x_max": a.x_max,
            }
            for a in areas
        ]
    )
    df.to_csv(out_path, index=False)
    print(f"Wrote {out_path}", flush=True)


def get_lat_lon_1d(ds: xr.Dataset) -> tuple[np.ndarray, np.ndarray]:
    if "lat" in ds.coords and ds["lat"].ndim == 1:
        lat = ds["lat"].values
    elif "latitude" in ds.coords and ds["latitude"].ndim == 1:
        lat = ds["latitude"].values
    else:
        raise RuntimeError("Expected 1D lat coordinate named 'lat' or 'latitude'.")

    if "lon" in ds.coords and ds["lon"].ndim == 1:
        lon = ds["lon"].values
    elif "longitude" in ds.coords and ds["longitude"].ndim == 1:
        lon = ds["longitude"].values
    else:
        raise RuntimeError("Expected 1D lon coordinate named 'lon' or 'longitude'.")

    return np.asarray(lat), np.asarray(lon)


def save_mask_npz(ds: xr.Dataset, mask: np.ndarray, name: str, **meta) -> None:
    lat1d, lon1d = get_lat_lon_1d(ds)
    out_path = CACHE_DIR / "risk" / f"{name}.npz"
    np.savez_compressed(
        out_path,
        mask=mask.astype(np.uint8),
        lat1d=np.asarray(lat1d, np.float32),
        lon1d=np.asarray(lon1d, np.float32),
        **{
            k: np.asarray(v) if isinstance(v, (list, tuple, np.ndarray)) else v
            for k, v in meta.items()
        },
    )
    print(f"Wrote mask snapshot: {out_path}", flush=True)
