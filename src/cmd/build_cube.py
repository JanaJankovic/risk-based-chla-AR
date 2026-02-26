import os
import shutil
from pathlib import Path
from typing import Iterable
from tqdm import tqdm
from src.utils.build import (
    DATA_ROOT,
    ZARR_OUT,
    SPATIAL_CHUNK,
    CONSOLIDATE_AT_END,
    configure_dask,
    infer_xy_dims,
    log,
    open_one_as_single_time_ds,
    open_zarr_time_set,
    recursive_delete_partials,
    time_from_filename,
    to_zarr_retry,
    consolidate_metadata_once,
)


def build_or_resume_zarr(data_root: Path, zarr_out: Path) -> Path:
    files = sorted(data_root.rglob("*.nc"))
    if not files:
        raise RuntimeError(f"No .nc files under: {data_root}")

    log(f"Found {len(files)} .nc files under {data_root}")
    log(f"Target Zarr: {zarr_out}")

    recursive_delete_partials(zarr_out)

    existing_dates = set()
    if zarr_out.exists():
        try:
            existing_dates = open_zarr_time_set(zarr_out)
            log(f"Resume: Zarr contains {len(existing_dates)} time steps.")
        except Exception:
            backup = zarr_out.with_name(zarr_out.name + ".corrupt_backup")
            if backup.exists():
                shutil.rmtree(backup, ignore_errors=True)
            log(f"Existing Zarr unreadable. Moving to: {backup}")
            try:
                os.replace(zarr_out, backup)
            except Exception:
                shutil.move(zarr_out, backup)
            existing_dates = set()

    todo: list[Path] = []
    for p in files:
        d = time_from_filename(p)
        if d not in existing_dates:
            todo.append(p)

    if not todo:
        log("Zarr already complete (nothing to append).")
        return zarr_out

    log(
        f"Files to append: {len(todo)} (skipping {len(files)-len(todo)} already present)"
    )

    it: Iterable[Path]
    if tqdm:
        it = tqdm(
            todo,
            desc="Building Zarr (append)",
            unit="file",
            dynamic_ncols=True,
            mininterval=0.5,
            ascii=True,
        )
    else:
        it = todo

    first_write = not zarr_out.exists()

    for p in it:
        ds = open_one_as_single_time_ds(p)
        chl_var = list(ds.data_vars)[0]
        ydim, xdim = infer_xy_dims(ds[chl_var])
        ds = ds.chunk({"time": 1, ydim: SPATIAL_CHUNK, xdim: SPATIAL_CHUNK})

        if first_write:
            to_zarr_retry(ds, zarr_out, mode="w", append_dim=None)
            first_write = False
        else:
            to_zarr_retry(ds, zarr_out, mode="a", append_dim="time")

        ds.close()

    recursive_delete_partials(zarr_out)
    log("Zarr build/resume complete.")
    return zarr_out


def main() -> None:
    configure_dask()
    build_or_resume_zarr(DATA_ROOT, ZARR_OUT)
    if CONSOLIDATE_AT_END:
        try:
            consolidate_metadata_once(ZARR_OUT)
        except Exception as e:
            log(f"WARNING: consolidate_metadata failed (non-fatal): {e}")


if __name__ == "__main__":
    main()
