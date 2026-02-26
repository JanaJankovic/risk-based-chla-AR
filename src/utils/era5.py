import io
from pathlib import Path
from typing import Dict, List
import zipfile
import gzip
import pandas as pd
from src.utils.dirs import CACHE_DIR

AREAS_INDEX_CSV = "data/areas_index.csv"
START = "1997-09-04"
END = "2025-04-30"
DATASET_TS = "reanalysis-era5-single-levels-timeseries"

CACHE = CACHE_DIR / "weather" / "era5_timeseries_cache"
OUT_DIR = CACHE_DIR / "weather" / "era5_project_out"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Request variables using CDS long names (as in the dataset form)
VARS_LONG: List[str] = [
    "2m_temperature",
    "2m_dewpoint_temperature",
    "maximum_2m_temperature_since_previous_post_processing",
    "minimum_2m_temperature_since_previous_post_processing",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "100m_u_component_of_wind",
    "100m_v_component_of_wind",
    "10m_u_component_of_neutral_wind",
    "10m_v_component_of_neutral_wind",
    "10m_wind_gust_since_previous_post_processing",
    "instantaneous_10m_wind_gust",
    "mean_sea_level_pressure",
    "surface_pressure",
    "boundary_layer_height",
    "mean_boundary_layer_dissipation",
    "total_precipitation",
    "convective_precipitation",
    "large_scale_precipitation",
    "precipitation_type",
    "surface_solar_radiation_downwards",
    "surface_solar_radiation_downward_clear_sky",
    "surface_net_solar_radiation",
    "surface_net_solar_radiation_clear_sky",
    "clear_sky_direct_solar_radiation_at_surface",
    "total_sky_direct_solar_radiation_at_surface",
    "surface_thermal_radiation_downwards",
    "surface_thermal_radiation_downward_clear_sky",
    "surface_net_thermal_radiation",
    "surface_net_thermal_radiation_clear_sky",
    "toa_incident_solar_radiation",
    "top_net_solar_radiation",
    "top_net_solar_radiation_clear_sky",
    "top_net_thermal_radiation",
    "top_net_thermal_radiation_clear_sky",
    "downward_uv_radiation_at_the_surface",
    "surface_latent_heat_flux",
    "surface_sensible_heat_flux",
    "evaporation",
    "potential_evaporation",
    "total_cloud_cover",
    "low_cloud_cover",
    "medium_cloud_cover",
    "high_cloud_cover",
    "cloud_base_height",
    "total_column_cloud_liquid_water",
    "total_column_cloud_ice_water",
    "vertically_integrated_moisture_divergence",
    "sea_surface_temperature",
    "skin_temperature",
    "significant_height_of_combined_wind_waves_and_swell",
    "mean_wave_period",
    "mean_wave_direction",
    "maximum_individual_wave_height",
    "ice_temperature_layer_1",
    "ice_temperature_layer_2",
    "ice_temperature_layer_3",
    "ice_temperature_layer_4",
]

# Canonical short-name mapping (ERA5 conventional names) used for output normalization
LONG_TO_SHORT: Dict[str, str] = {
    "2m_temperature": "t2m",
    "2m_dewpoint_temperature": "d2m",
    "maximum_2m_temperature_since_previous_post_processing": "mx2t",
    "minimum_2m_temperature_since_previous_post_processing": "mn2t",
    "10m_u_component_of_wind": "u10",
    "10m_v_component_of_wind": "v10",
    "100m_u_component_of_wind": "u100",
    "100m_v_component_of_wind": "v100",
    "10m_u_component_of_neutral_wind": "u10n",
    "10m_v_component_of_neutral_wind": "v10n",
    "10m_wind_gust_since_previous_post_processing": "fg10",
    "instantaneous_10m_wind_gust": "i10fg",
    "mean_sea_level_pressure": "msl",
    "surface_pressure": "sp",
    "boundary_layer_height": "blh",
    "mean_boundary_layer_dissipation": "mbld",
    "total_precipitation": "tp",
    "convective_precipitation": "cp",
    "large_scale_precipitation": "lsp",
    "precipitation_type": "ptype",
    "surface_solar_radiation_downwards": "ssrd",
    "surface_solar_radiation_downward_clear_sky": "ssrdc",
    "surface_net_solar_radiation": "ssr",
    "surface_net_solar_radiation_clear_sky": "ssrc",
    "clear_sky_direct_solar_radiation_at_surface": "cdir",
    "total_sky_direct_solar_radiation_at_surface": "fdir",
    "surface_thermal_radiation_downwards": "strd",
    "surface_thermal_radiation_downward_clear_sky": "strdc",
    "surface_net_thermal_radiation": "str",
    "surface_net_thermal_radiation_clear_sky": "strc",
    "toa_incident_solar_radiation": "tisr",
    "top_net_solar_radiation": "tsr",
    "top_net_solar_radiation_clear_sky": "tsrc",
    "top_net_thermal_radiation": "ttr",
    "top_net_thermal_radiation_clear_sky": "ttrc",
    "downward_uv_radiation_at_the_surface": "uvb",
    "surface_latent_heat_flux": "slhf",
    "surface_sensible_heat_flux": "sshf",
    "evaporation": "e",
    "potential_evaporation": "pev",
    "total_cloud_cover": "tcc",
    "low_cloud_cover": "lcc",
    "medium_cloud_cover": "mcc",
    "high_cloud_cover": "hcc",
    "cloud_base_height": "cbh",
    "total_column_cloud_liquid_water": "tclw",
    "total_column_cloud_ice_water": "tciw",
    "vertically_integrated_moisture_divergence": "vimd",
    "sea_surface_temperature": "sst",
    "skin_temperature": "skt",
    "significant_height_of_combined_wind_waves_and_swell": "swh",
    "mean_wave_period": "mwp",
    "mean_wave_direction": "mwd",
    "maximum_individual_wave_height": "hmax",
    "ice_temperature_layer_1": "istl1",
    "ice_temperature_layer_2": "istl2",
    "ice_temperature_layer_3": "istl3",
    "ice_temperature_layer_4": "istl4",
}
SHORT_TO_LONG = {v: k for k, v in LONG_TO_SHORT.items()}

TEMP_K = {
    "t2m",
    "d2m",
    "mx2t",
    "mn2t",
    "sst",
    "skt",
    "istl1",
    "istl2",
    "istl3",
    "istl4",
}
PRESSURE_PA = {"msl", "sp"}
DEPTH_M = {"tp", "cp", "lsp", "e", "pev"}
ENERGY_J = {
    "ssrd",
    "ssrdc",
    "ssr",
    "ssrc",
    "cdir",
    "fdir",
    "strd",
    "strdc",
    "str",
    "strc",
    "tisr",
    "tsr",
    "tsrc",
    "ttr",
    "ttrc",
    "uvb",
    "slhf",
    "sshf",
}
CATEGORICAL_MODE = {"ptype"}
ZIP_MAGIC = b"PK\x03\x04"
GZ_MAGIC = b"\x1f\x8b"


def _read_csv_bytes(raw: bytes) -> pd.DataFrame:
    for enc in ("utf-8", "cp1252", "latin1"):
        try:
            s = raw.decode(enc)
            return pd.read_csv(io.StringIO(s), sep=None, engine="python")
        except UnicodeDecodeError:
            continue
    raise ValueError("Payload not decodable as CSV text (utf-8/cp1252/latin1).")


def read_cds_timeseries(path: Path) -> pd.DataFrame:
    p = Path(path)
    head = p.read_bytes()[:4]
    if head.startswith(ZIP_MAGIC):
        with zipfile.ZipFile(p, "r") as z:
            names = z.namelist()
            csvs = [n for n in names if n.lower().endswith(".csv")]
            target = csvs[0] if csvs else names[0]
            raw = z.read(target)
        return _read_csv_bytes(raw)
    if head.startswith(GZ_MAGIC):
        raw = gzip.decompress(p.read_bytes())
        return _read_csv_bytes(raw)
    return _read_csv_bytes(p.read_bytes())
