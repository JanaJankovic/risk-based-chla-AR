import numpy as np
import pandas as pd

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from src.utils.dirs import (
    DATA_DIR,
    FINAL_RUNS_CSV,
    PLOT_DIR,
    CACHE_DIR,
)
from src.utils.config import ROW_ORDER
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import contextily as cx
import xyzservices.providers as xyz
from pyproj import Transformer
import geopandas as gpd
import matplotlib.patheffects as pe
import colorsys


def _row_label(model: str) -> Optional[str]:
    mf = str(model).lower().strip()
    if mf == "naive_seasonal_doy":
        return "NAIVE"
    if mf == "ridge":
        return "RIDGE"
    if mf in {"xgb", "xgboost"}:
        return "XGBOOST"
    return None


def _adjust_lightness(color: str, factor: float) -> tuple[float, float, float]:
    """
    factor > 1 => lighter, factor < 1 => darker
    """
    r, g, b = mcolors.to_rgb(color)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    l = max(0.0, min(1.0, l * factor))
    rr, gg, bb = colorsys.hls_to_rgb(h, l, s)
    return (rr, gg, bb)


def make_degradation_barplot_exog0() -> None:
    df = pd.read_csv(FINAL_RUNS_CSV)

    need = {"model", "dataset", "exog", "kge", "rmse", "mape"}
    miss = need - set(df.columns)
    if miss:
        raise ValueError(f"{FINAL_RUNS_CSV} missing columns: {sorted(miss)}")

    if "forecast_horizon" in df.columns:
        h_col = "forecast_horizon"
    elif "train_horizon" in df.columns:
        h_col = "train_horizon"
    else:
        raise ValueError("Missing horizon column: forecast_horizon (or train_horizon)")

    df["exog"] = pd.to_numeric(df["exog"], errors="coerce")
    df = df[df["exog"] == 0].copy()
    if df.empty:
        raise ValueError("No rows with exog=0.")

    horizons = [30, 180, 365]
    df[h_col] = pd.to_numeric(df[h_col], errors="coerce")
    df = df[df[h_col].isin(horizons)].copy()
    if df.empty:
        raise ValueError(f"No rows for horizons {horizons} with exog=0.")

    df["row"] = [_row_label(m) for m in df["model"].astype(str)]
    df = df[df["row"].notna()].copy()
    if df.empty:
        raise ValueError("No rows matched model mapping. Fix _row_label().")

    for c in ["kge", "rmse", "mape"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    def _area_num(ds: str) -> int:
        s = str(ds)
        digits = "".join(ch for ch in s if ch.isdigit())
        return int(digits) if digits else 0

    df["area_n"] = df["dataset"].map(_area_num)
    df["group"] = np.where(
        df["area_n"].between(1, 5),
        "selected",
        np.where(df["area_n"].between(6, 10), "random", ""),
    )
    df = df[df["group"].isin(["selected", "random"])].copy()
    if df.empty:
        raise ValueError("No datasets matched selected/random split (areas 1–10).")

    # dedupe per (dataset,row,h)
    key_cols = ["dataset", "row", h_col]
    if "score" in df.columns:
        df["score"] = pd.to_numeric(df["score"], errors="coerce")
        df = (
            df.sort_values(
                key_cols + ["score", "kge", "rmse", "mape"],
                ascending=[True, True, True, False, False, True, True],
            )
            .drop_duplicates(key_cols, keep="first")
            .copy()
        )
    else:
        df = (
            df.sort_values(
                key_cols + ["kge", "rmse", "mape"],
                ascending=[True, True, True, False, True, True],
            )
            .drop_duplicates(key_cols, keep="first")
            .copy()
        )

    # best across areas per (group, model, horizon)
    agg = (
        df.groupby(["group", "row", h_col])[["kge", "rmse", "mape"]]
        .agg(
            kge_best=("kge", "max"),
            rmse_best=("rmse", "min"),
            mape_best=("mape", "min"),
        )
        .reset_index()
        .rename(columns={"row": "model", h_col: "h"})
    )

    base_color = {"NAIVE": "tab:blue", "RIDGE": "tab:orange", "XGBOOST": "tab:green"}
    shade = {"selected": 1.35, "random": 0.75}

    metrics = [
        ("kge_best", "KGE (best=max)", 3),
        ("rmse_best", "RMSE (best=min)", 3),
        ("mape_best", "MAPE (best=min)", 3),
    ]

    models = ROW_ORDER[:]  # 3
    groups = ["random", "selected"]  # 2 (small gap between these two)
    horizons = [30, 180, 365]

    # ---------- x layout: horizon blocks separated by BIG gaps ----------
    # Within each horizon: model blocks separated by SMALL gaps, and each model has 2 bars adjacent.
    big_gap = 2.8  # gap between horizon blocks (in "slot units")
    small_gap = 0.55  # gap between model blocks inside a horizon (in "slot units")
    pair_gap = 0.10  # tiny gap between random/selected inside a model (in "slot units")

    slot_x = []  # absolute x positions
    slot_lbl = []  # (h, model, group)

    x = 0.0
    horizon_centers = []
    for hi, h in enumerate(horizons):
        start_x = x

        for mi, m in enumerate(models):
            # random, selected
            slot_x.append(x)
            slot_lbl.append((h, m, "random"))
            x += 1.0 + pair_gap
            slot_x.append(x)
            slot_lbl.append((h, m, "selected"))
            x += 1.0

            if mi < len(models) - 1:
                x += small_gap

        end_x = x
        horizon_centers.append((start_x + end_x) / 2.0)

        if hi < len(horizons) - 1:
            x += big_gap

    slot_x = np.array(slot_x, dtype=float)
    horizon_centers = np.array(horizon_centers, dtype=float)

    # bar width based on smallest spacing
    uniq = np.sort(np.unique(slot_x))
    dmin = np.min(np.diff(uniq)) if uniq.size > 1 else 0.8
    bar_w = 0.85 * dmin

    fig, axes = plt.subplots(1, 3, figsize=(20, 5), sharex=True)

    def _annotate(ax, x0: float, y0: float, nd: int):
        if not np.isfinite(y0):
            return
        yl0, yl1 = ax.get_ylim()
        dy = 0.01 * (yl1 - yl0) if yl1 > yl0 else 0.01
        ax.text(
            float(x0),
            float(y0) + dy,
            f"{float(y0):.{nd}f}",
            ha="center",
            va="bottom",
            fontsize=7,
            clip_on=True,
        )

    for ax, (key, title, nd) in zip(axes, metrics):
        vv = agg[key].to_numpy(dtype=float)
        vv = vv[np.isfinite(vv)]
        if vv.size:
            y0, y1 = float(vv.min()), float(vv.max())
            rng = y1 - y0
            pad = 0.10 * rng if rng > 0 else 0.10 * (abs(y0) + abs(y1) + 1.0)
            ax.set_ylim(y0 - pad, y1 + pad)

        # draw bars in the precomputed order
        for sx, (h, m, g) in zip(slot_x, slot_lbl):
            sub = agg[(agg["h"] == h) & (agg["model"] == m) & (agg["group"] == g)]
            y = float(sub.iloc[0][key]) if not sub.empty else np.nan

            col = _adjust_lightness(base_color[m], shade[g])
            ax.bar(sx, y, width=bar_w, color=col)
            _annotate(ax, sx, y, nd=nd)

        # X ticks only at horizon centers
        ax.set_xticks(horizon_centers)
        ax.set_xticklabels([f"h={h}" for h in horizons])
        ax.set_title(title)
        ax.set_xlabel("Horizon block")
        ax.grid(alpha=0.3, axis="y")

    axes[0].set_ylabel("Metric value")

    # Legend: model colors + gray swatches for group shading
    model_handles = [
        plt.Line2D([0], [0], color=base_color[m], lw=3, label=m) for m in models
    ]
    selected_patch = plt.Rectangle(
        (0, 0), 1, 1, facecolor=(0.85, 0.85, 0.85), edgecolor="none", label="selected"
    )
    random_patch = plt.Rectangle(
        (0, 0), 1, 1, facecolor=(0.55, 0.55, 0.55), edgecolor="none", label="random"
    )
    axes[-1].legend(
        handles=model_handles + [selected_patch, random_patch], loc="best", fontsize=9
    )

    fig.tight_layout()
    fig.savefig(PLOT_DIR / "degradation_bar.png", dpi=200)
    plt.close(fig)


def plot_mask_overlays_on_map(
    mask_paths: list[Path],
    *,
    out_dir: Path,
    color: str = "red",
    alpha: float = 0.55,
    pad_m: float = 15_000,
    tiles_zoom: int = 7,
    dpi: int = 600,
    figsize=(12, 10),
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    provider = xyz.CartoDB.PositronNoLabels
    tr = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)

    def _load_npz_any(p: Path):
        z = np.load(p, allow_pickle=False)
        keys = list(z.files)

        # main array
        arr = None
        for k in ["mask", "values", "arr"]:
            if k in keys:
                arr = np.asarray(z[k])
                break
        if arr is None:
            if not keys:
                raise ValueError(f"{p} has no arrays")
            arr = np.asarray(z[keys[0]])

        # coords (optional)
        lat1d = np.asarray(z["lat1d"], np.float32) if "lat1d" in keys else None
        lon1d = np.asarray(z["lon1d"], np.float32) if "lon1d" in keys else None
        lat2d = np.asarray(z["lat2d"], np.float32) if "lat2d" in keys else None
        lon2d = np.asarray(z["lon2d"], np.float32) if "lon2d" in keys else None
        if lat2d is not None and lat2d.size == 0:
            lat2d = None
        if lon2d is not None and lon2d.size == 0:
            lon2d = None

        return arr, lat1d, lon1d, lat2d, lon2d

    def _coords_2d(values, lat1d, lon1d, lat2d, lon2d):
        v = np.asarray(values)

        if (
            lat2d is not None
            and lon2d is not None
            and lat2d.shape == v.shape
            and lon2d.shape == v.shape
        ):
            lat = np.asarray(lat2d, np.float32)
            lon = np.asarray(lon2d, np.float32)
        else:
            lat = np.asarray(lat1d, np.float32)
            lon = np.asarray(lon1d, np.float32)
            if lat is None or lon is None or lat.ndim != 1 or lon.ndim != 1:
                raise RuntimeError(
                    "Missing usable coordinates (need lat2d/lon2d or lat1d/lon1d)"
                )
            lon, lat = np.meshgrid(lon, lat)

        finite_lon = np.isfinite(lon)
        if np.any(finite_lon):
            lon_max = float(np.nanmax(lon[finite_lon]))
            lon_min = float(np.nanmin(lon[finite_lon]))
            if lon_max > 180.0 and lon_min >= 0.0:
                lon = ((lon + 180.0) % 360.0) - 180.0

        return lat, lon

    def _single_color_cmap(color: str, alpha: float):
        if color == "red":
            rgb = (0.80, 0.0, 0.0)
        elif color == "green":
            rgb = (0.0, 0.60, 0.0)
        elif color == "blue":
            rgb = (0.0, 0.35, 0.90)
        else:
            raise ValueError("color must be 'red', 'green', or 'blue'")

        # two-level cmap: 0 -> transparent, 1 -> solid alpha
        arr = np.array(
            [
                [rgb[0], rgb[1], rgb[2], 0.0],
                [rgb[0], rgb[1], rgb[2], float(alpha)],
            ],
            dtype=np.float32,
        )
        return mcolors.ListedColormap(arr)

    # fallback coords source
    fallback_coords_npz = CACHE_DIR / "risk" / "risk.npz"
    v_ref, lat1d_ref, lon1d_ref, lat2d_ref, lon2d_ref = _load_npz_any(
        fallback_coords_npz
    )
    lat_ref, lon_ref = _coords_2d(v_ref, lat1d_ref, lon1d_ref, lat2d_ref, lon2d_ref)
    xx_ref, yy_ref = tr.transform(lon_ref, lat_ref)

    # global extent from reference grid
    finite = np.isfinite(xx_ref) & np.isfinite(yy_ref)
    if not np.any(finite):
        raise RuntimeError("Reference coordinates have no finite pixels")
    x_min = float(np.nanmin(xx_ref[finite]))
    x_max = float(np.nanmax(xx_ref[finite]))
    y_min = float(np.nanmin(yy_ref[finite]))
    y_max = float(np.nanmax(yy_ref[finite]))

    cmap = _single_color_cmap(color, alpha)
    norm = mcolors.Normalize(vmin=0.0, vmax=1.0)

    for mp in mask_paths:
        arr, lat1d, lon1d, lat2d, lon2d = _load_npz_any(mp)

        # coords: use mask coords if present, else fallback
        have_coords = (lat2d is not None and lon2d is not None) or (
            lat1d is not None and lon1d is not None
        )

        if have_coords:
            lat, lon = _coords_2d(arr, lat1d, lon1d, lat2d, lon2d)
            xx, yy = tr.transform(lon, lat)
        else:
            xx, yy = xx_ref, yy_ref

        m = np.asarray(arr)
        # binary mask: True where >0 / True
        m_bin = (m.astype(np.float32) > 0.0) if m.dtype != bool else m
        overlay = np.where(m_bin, 1.0, 0.0).astype(np.float32)

        # mask out invalid coords
        valid = np.isfinite(xx) & np.isfinite(yy)
        overlay = np.ma.masked_array(overlay, mask=~valid)

        fig, ax = plt.subplots(figsize=figsize)
        ax.set_xlim(x_min - pad_m, x_max + pad_m)
        ax.set_ylim(y_min - pad_m, y_max + pad_m)

        cx.add_basemap(
            ax,
            source=provider,
            zoom=tiles_zoom,
            reset_extent=False,
            interpolation="bilinear",
        )

        ax.pcolormesh(
            xx,
            yy,
            overlay,
            shading="auto",
            cmap=cmap,
            norm=norm,
            zorder=3,
        )

        ax.set_axis_off()
        ax.set_title(mp.stem)

        plt.tight_layout()
        plt.savefig(out_dir / f"{mp.stem}.png", dpi=dpi, bbox_inches="tight")
        plt.close(fig)


def plot_map_overlay(
    dates=("2021-08-15", "2022-08-15", "2023-08-15", "2024-08-15"),
):

    # sharper + closer
    q_clip = 0.99
    alpha_max = 0.85

    pad_m = 15_000
    tiles_zoom = 7
    dpi = 600
    figsize = (12, 10)

    # higher-quality basemap, no labels
    provider = xyz.CartoDB.PositronNoLabels
    tr = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)

    def _load_npz(p: Path):
        z = np.load(p, allow_pickle=False)
        values = np.asarray(z["values"], np.float32)

        lat1d = np.asarray(z["lat1d"], np.float32) if "lat1d" in z.files else None
        lon1d = np.asarray(z["lon1d"], np.float32) if "lon1d" in z.files else None

        lat2d = np.asarray(z["lat2d"], np.float32) if "lat2d" in z.files else None
        lon2d = np.asarray(z["lon2d"], np.float32) if "lon2d" in z.files else None
        if lat2d is not None and lat2d.size == 0:
            lat2d = None
        if lon2d is not None and lon2d.size == 0:
            lon2d = None

        var = str(z["var"]) if "var" in z.files else None
        date = str(z["date"]) if "date" in z.files else None
        return values, lat1d, lon1d, lat2d, lon2d, var, date

    def _alpha_cmap(color: str):
        if color == "green":
            rgb = (0.0, 0.60, 0.0)
        elif color == "red":
            rgb = (0.80, 0.0, 0.0)
        else:
            raise ValueError("color must be 'green' or 'red'")

        n = 256
        arr = np.zeros((n, 4), np.float32)
        arr[:, 0] = rgb[0]
        arr[:, 1] = rgb[1]
        arr[:, 2] = rgb[2]
        arr[:, 3] = np.linspace(0.0, alpha_max, n, dtype=np.float32)
        return mcolors.ListedColormap(arr)

    def _norm_vmax(values: np.ndarray):
        finite = np.isfinite(values)
        if not np.any(finite):
            return 1.0
        vv = values[finite]
        vv_pos = vv[vv > 0]
        base = vv_pos if vv_pos.size > 0 else vv
        vmax = float(np.nanquantile(base, q_clip))
        vmax = vmax if vmax > 0 else float(np.nanmax(base))
        return vmax if vmax > 0 else 1.0

    def _coords_2d(values, lat1d, lon1d, lat2d, lon2d):
        v = np.asarray(values, np.float32)

        if (
            lat2d is not None
            and lon2d is not None
            and lat2d.shape == v.shape
            and lon2d.shape == v.shape
        ):
            lat = np.asarray(lat2d, np.float32)
            lon = np.asarray(lon2d, np.float32)
        else:
            lat = np.asarray(lat1d, np.float32)
            lon = np.asarray(lon1d, np.float32)
            if lat.ndim != 1 or lon.ndim != 1:
                raise RuntimeError(
                    "Missing usable coordinates in cache (need lat2d/lon2d or lat1d/lon1d)"
                )
            lon, lat = np.meshgrid(lon, lat)

        finite_lon = np.isfinite(lon)
        if np.any(finite_lon):
            lon_max = float(np.nanmax(lon[finite_lon]))
            lon_min = float(np.nanmin(lon[finite_lon]))
            if lon_max > 180.0 and lon_min >= 0.0:
                lon = ((lon + 180.0) % 360.0) - 180.0

        return lat, lon

    def _load_areas_3857():
        p = DATA_DIR / "areas.geojson"
        gdf = gpd.read_file(p)
        if gdf.crs is None:
            gdf = gdf.set_crs("EPSG:4326")
        return gdf.to_crs(epsg=3857)

    def _draw_area_labels(ax, gdf_3857, label_field="area_id", fontsize=10):
        def _fmt_area_label(v):
            try:
                n = int(v)
            except (TypeError, ValueError):
                return None
            if 1 <= n <= 5:
                return f"A{n}"
            if 6 <= n <= 10:
                return f"R{n - 5}"
            return None  # hide anything outside 1..10

        # prefer lon_c/lat_c from properties if present in file (still in 4326) -> compute points in 3857
        if ("lon_c" in gdf_3857.columns) and ("lat_c" in gdf_3857.columns):
            gdf_ll = gdf_3857.to_crs(epsg=4326)
            pts = gpd.GeoSeries(
                gpd.points_from_xy(gdf_ll["lon_c"], gdf_ll["lat_c"]),
                crs=gdf_ll.crs,
            ).to_crs(epsg=3857)
            xs = pts.x
            ys = pts.y
        else:
            rp = gdf_3857.geometry.representative_point()
            xs = rp.x
            ys = rp.y

        if label_field not in gdf_3857.columns:
            return

        for i, row in gdf_3857.iterrows():
            raw = row.get(label_field, None)
            lbl = _fmt_area_label(raw)
            if lbl is None:
                continue

            txt = ax.text(
                float(xs.loc[i]),
                float(ys.loc[i]),
                lbl,
                ha="center",
                va="center",
                fontsize=fontsize,
                zorder=10,
            )
            txt.set_path_effects([pe.withStroke(linewidth=3, foreground="white")])

    # ---------- ONE global extent (keep all plots comparable) ----------
    xs_all, ys_all = [], []

    for d in dates:
        d = pd.to_datetime(d).strftime("%Y-%m-%d")
        p = CACHE_DIR / "risk" / f"chla_{d}.npz"
        values, lat1d, lon1d, lat2d, lon2d, _, _ = _load_npz(p)

        lat, lon = _coords_2d(values, lat1d, lon1d, lat2d, lon2d)
        finite = np.isfinite(values) & np.isfinite(lat) & np.isfinite(lon)
        if not np.any(finite):
            continue

        xx, yy = tr.transform(lon, lat)
        xs_all.append(xx[finite])
        ys_all.append(yy[finite])

    values, lat1d, lon1d, lat2d, lon2d, _, _ = _load_npz(
        CACHE_DIR / "risk" / "risk.npz"
    )
    lat, lon = _coords_2d(values, lat1d, lon1d, lat2d, lon2d)
    finite = np.isfinite(values) & np.isfinite(lat) & np.isfinite(lon)
    if np.any(finite):
        xx, yy = tr.transform(lon, lat)
        xs_all.append(xx[finite])
        ys_all.append(yy[finite])

    # include polygon extent too (so area-only plot matches)
    areas_3857 = _load_areas_3857()
    minx, miny, maxx, maxy = areas_3857.total_bounds
    xs_all.append(np.asarray([minx, maxx], dtype=np.float32))
    ys_all.append(np.asarray([miny, maxy], dtype=np.float32))

    if not xs_all:
        raise RuntimeError(
            "Could not compute a global extent (no finite pixels found)."
        )

    x_min = float(np.nanmin(np.concatenate(xs_all)))
    x_max = float(np.nanmax(np.concatenate(xs_all)))
    y_min = float(np.nanmin(np.concatenate(ys_all)))
    y_max = float(np.nanmax(np.concatenate(ys_all)))

    def _plot_one(
        values, lat1d, lon1d, lat2d, lon2d, title, out_path, color: str, mask_mode: str
    ):
        v = np.asarray(values, np.float32)
        lat, lon = _coords_2d(v, lat1d, lon1d, lat2d, lon2d)

        finite = np.isfinite(v) & np.isfinite(lat) & np.isfinite(lon)
        if mask_mode == "pos_if_any":
            pos = finite & (v > 0)
            mask = pos if np.any(pos) else finite
        elif mask_mode == "finite":
            mask = finite
        else:
            raise ValueError("mask_mode must be 'pos_if_any' or 'finite'")

        if not np.any(mask):
            raise RuntimeError(f"No plottable pixels: {out_path.name}")

        vmax = _norm_vmax(v[mask])
        v_plot = np.ma.masked_array(np.clip(v, 0.0, vmax), mask=~mask)
        xx, yy = tr.transform(lon, lat)

        fig, ax = plt.subplots(figsize=figsize)
        ax.set_xlim(x_min - pad_m, x_max + pad_m)
        ax.set_ylim(y_min - pad_m, y_max + pad_m)

        cx.add_basemap(
            ax,
            source=provider,
            zoom=tiles_zoom,
            reset_extent=False,
            interpolation="bilinear",
        )

        cmap = _alpha_cmap(color)
        norm = mcolors.Normalize(vmin=0.0, vmax=vmax)

        pm = ax.pcolormesh(
            xx,
            yy,
            v_plot,
            shading="auto",
            cmap=cmap,
            norm=norm,
            zorder=3,
        )

        ax.set_axis_off()
        ax.set_title(title)

        cb = plt.colorbar(pm, ax=ax, fraction=0.035, pad=0.02)
        cb.set_label(f"value (alpha; vmax≈q{q_clip:.2f}={vmax:.3g})")

        plt.tight_layout()
        plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)

    def _plot_areas_only(title: str, out_path: Path):
        fig, ax = plt.subplots(figsize=figsize)
        ax.set_xlim(x_min - pad_m, x_max + pad_m)
        ax.set_ylim(y_min - pad_m, y_max + pad_m)

        cx.add_basemap(
            ax,
            source=provider,
            zoom=tiles_zoom,
            reset_extent=False,
            interpolation="bilinear",
        )

        # fill like your example + outline
        areas_3857.plot(
            ax=ax,
            color="#ff6b6b",
            alpha=0.40,
            edgecolor="black",
            linewidth=1.0,
            zorder=5,
        )
        _draw_area_labels(ax, areas_3857, label_field="area_id", fontsize=10)

        ax.set_axis_off()
        ax.set_title(title)
        plt.tight_layout()
        plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)

    def _plot_risk_with_areas(title: str, out_path: Path):
        # base: risk overlay
        values, lat1d, lon1d, lat2d, lon2d, _, _ = _load_npz(
            CACHE_DIR / "risk" / "risk.npz"
        )
        v = np.asarray(values, np.float32)
        lat, lon = _coords_2d(v, lat1d, lon1d, lat2d, lon2d)

        finite = np.isfinite(v) & np.isfinite(lat) & np.isfinite(lon)
        pos = finite & (v > 0)
        mask = pos if np.any(pos) else finite
        if not np.any(mask):
            raise RuntimeError("No plottable risk pixels")

        vmax = _norm_vmax(v[mask])
        v_plot = np.ma.masked_array(np.clip(v, 0.0, vmax), mask=~mask)
        xx, yy = tr.transform(lon, lat)

        fig, ax = plt.subplots(figsize=figsize)
        ax.set_xlim(x_min - pad_m, x_max + pad_m)
        ax.set_ylim(y_min - pad_m, y_max + pad_m)

        cx.add_basemap(
            ax,
            source=provider,
            zoom=tiles_zoom,
            reset_extent=False,
            interpolation="bilinear",
        )

        cmap = _alpha_cmap("red")
        norm = mcolors.Normalize(vmin=0.0, vmax=vmax)

        pm = ax.pcolormesh(
            xx,
            yy,
            v_plot,
            shading="auto",
            cmap=cmap,
            norm=norm,
            zorder=3,
        )

        # overlay: area outlines + ids (no fill so risk stays visible)
        areas_3857.plot(
            ax=ax,
            facecolor="none",
            edgecolor="black",
            linewidth=1.2,
            zorder=8,
        )
        _draw_area_labels(ax, areas_3857, label_field="area_id", fontsize=10)

        ax.set_axis_off()
        ax.set_title(title)

        cb = plt.colorbar(pm, ax=ax, fraction=0.035, pad=0.02)
        cb.set_label(f"value (alpha; vmax≈q{q_clip:.2f}={vmax:.3g})")

        plt.tight_layout()
        plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)

    # ---------- chla plots ----------
    for d in dates:
        d = pd.to_datetime(d).strftime("%Y-%m-%d")
        p = CACHE_DIR / "risk" / f"chla_{d}.npz"
        values, lat1d, lon1d, lat2d, lon2d, var, _ = _load_npz(p)
        name = var or "chla"
        _plot_one(
            values,
            lat1d,
            lon1d,
            lat2d,
            lon2d,
            title=f"{name} snapshot {d}",
            out_path=PLOT_DIR / f"chla_{d}.png",
            color="green",
            mask_mode="finite",
        )

    # ---------- risk plot ----------
    values, lat1d, lon1d, lat2d, lon2d, _, _ = _load_npz(
        CACHE_DIR / "risk" / "risk.npz"
    )
    _plot_one(
        values,
        lat1d,
        lon1d,
        lat2d,
        lon2d,
        title="risk",
        out_path=PLOT_DIR / "risk.png",
        color="red",
        mask_mode="pos_if_any",
    )

    # ---------- extra 1: areas only ----------
    _plot_areas_only(
        title="Observed endangered areas",
        out_path=PLOT_DIR / "areas.png",
    )

    # ---------- extra 2: risk + areas ----------
    _plot_risk_with_areas(
        title="risk + selected areas",
        out_path=PLOT_DIR / "risk_with_areas.png",
    )
