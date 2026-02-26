# download_cmems_with_chunked_progress.py
import os
from pathlib import Path
from dotenv import load_dotenv
import copernicusmarine
from dotenv import load_dotenv, find_dotenv
from src.utils.dirs import CACHE

OUT_DIR = CACHE / "data" / "cmems_bal_plankton_l3_all"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATASET_ID = "cmems_obs-oc_bal_bgc-plankton_my_l3-multi-1km_P1D"
FILELIST_NAME = "files_to_download.txt"
FILELIST_PATH = OUT_DIR / FILELIST_NAME

CHUNK_SIZE = 10  # controls your outer progress granularity (10 files per batch)


def must_env(name: str) -> str:
    v = os.getenv(name)
    if not v:
        raise RuntimeError(f"Missing {name}")
    return v


def write_chunk(path: Path, lines: list[str]):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    load_dotenv(find_dotenv(), override=False)

    username = must_env("COPERNICUSMARINE_USERNAME")
    password = must_env("COPERNICUSMARINE_PASSWORD")

    # parallelism for the toolbox downloader
    conc = os.getenv("COPERNICUSMARINE_GET_CONCURRENT_DOWNLOADS", "16").strip()
    os.environ["COPERNICUSMARINE_GET_CONCURRENT_DOWNLOADS"] = conc

    # 1) Generate the master file list (contains s3:// URIs)
    copernicusmarine.get(
        dataset_id=DATASET_ID,
        username=username,
        password=password,
        output_directory=str(OUT_DIR),
        create_file_list=FILELIST_NAME,  # filename only
        disable_progress_bar=True,
    )

    lines = [
        ln.strip()
        for ln in FILELIST_PATH.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    total = len(lines)
    print(f"Total files in list: {total}")

    # 2) Download in chunks so you can see exact batch progress
    chunks_dir = OUT_DIR / "chunks"
    chunks_dir.mkdir(exist_ok=True)

    for i in range(0, total, CHUNK_SIZE):
        j = min(i + CHUNK_SIZE, total)
        chunk_file = chunks_dir / f"chunk_{i:05d}_{j-1:05d}.txt"
        write_chunk(chunk_file, lines[i:j])

        print(f"Downloading files {i+1}-{j} / {total}  (chunk {chunk_file.name})")

        copernicusmarine.get(
            dataset_id=DATASET_ID,
            username=username,
            password=password,
            output_directory=str(OUT_DIR),
            file_list=str(chunk_file),  # can be absolute path
            skip_existing=True,
            overwrite=False,
            disable_progress_bar=False,  # keep internal progress bar
        )

    print("OK")


if __name__ == "__main__":
    main()
