import json
import time
import requests
from src.utils.dirs import CACHE_DIR

URL = "https://gis.ices.dk/gis/rest/services/External_reference_layers/HELCOM_subbasins/MapServer/0/query"


def fetch_helcom_subbasins_geojson(timeout=180, max_retries=5):
    # First: get ObjectIDs only (tiny response)
    params_ids = {
        "where": "1=1",
        "returnIdsOnly": "true",
        "f": "json",
    }

    for attempt in range(max_retries):
        try:
            r = requests.get(URL, params=params_ids, timeout=timeout)
            r.raise_for_status()
            obj_ids = r.json()["objectIds"]
            break
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            time.sleep(2 * (attempt + 1))

    # Then: fetch features in pages by ObjectIDs
    feats = []
    obj_ids = sorted(obj_ids)
    page = 50  # small to avoid timeouts

    for i in range(0, len(obj_ids), page):
        chunk = obj_ids[i : i + page]
        params_page = {
            "objectIds": ",".join(map(str, chunk)),
            "outFields": "level_2,HELCOM_ID",
            "returnGeometry": "true",
            "f": "geojson",
            "outSR": "4326",
        }

        for attempt in range(max_retries):
            try:
                r = requests.get(URL, params=params_page, timeout=timeout)
                r.raise_for_status()
                gj = r.json()
                feats.extend(gj.get("features", []))
                break
            except Exception:
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 * (attempt + 1))

    return {"type": "FeatureCollection", "features": feats}


def main():
    geojson = fetch_helcom_subbasins_geojson()
    with open(CACHE_DIR / "helcom_basins.geojson", "w", encoding="utf-8") as f:
        json.dump(geojson, f, ensure_ascii=False)

    print("Saved: helcom_basins.geojson")
