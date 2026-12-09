"""
Download large model/data files from HuggingFace Hub at startup.
Run automatically by app.py before uvicorn starts.
"""
import os
from pathlib import Path

REPO_ID = "Turki-Almurahhem/thaman-models"

FILES = [
    "models/thaman_stack.pkl",
    "models/riyadh_stack.pkl",
    "models/xgboost_model.json",
    "models/luxury_model.json",
    "models/meta.json",
    "models/riyadh_meta.json",
    "data/raw/nyc_coastline_pts.npy",
    "data/raw/nyc_bike_lanes.geojson",
    "data/processed/features.csv",   # NYC sales index for nearby lookup (84MB)
    "data/processed/features_riyadh.csv",  # Riyadh district stats — required for /predict/riyadh accuracy
    "data/processed/features_riyadh_v2.csv",  # + Bayut district features the model was trained on (served from here)
    "data/raw/overture_poi_buckets.npz",     # NYC POI BallTrees (compact) — else POI features zero
    "data/raw/nyc_citibike_stations.csv",    # Citi Bike proximity features
    "data/raw/nyc_commuter_rail_stations.csv",  # commuter rail features
    "data/raw/sales_geocoded.csv",           # NYC sales heatmap layer (54MB)
    # Brand PNG icons (Space git remote rejects binaries)
    "frontend/shared/brand/favicon-32.png",
    "frontend/shared/brand/app-icon-180.png",
    "frontend/shared/brand/app-icon-512.png",
    "frontend/shared/brand/og-image.png",
    "frontend/shared/fonts/plex-arabic-arabic-400.woff2",
    "frontend/shared/fonts/plex-arabic-arabic-600.woff2",
    "frontend/shared/fonts/plex-arabic-arabic-700.woff2",
    "frontend/shared/fonts/plex-sans-latin-400.woff2",
    "frontend/shared/fonts/plex-sans-latin-500.woff2",
    "frontend/shared/fonts/plex-sans-latin-600.woff2",
    "frontend/shared/fonts/plex-sans-latin-700.woff2",
]


def download_if_missing():
    from huggingface_hub import hf_hub_download
    for path in FILES:
        if os.path.exists(path):
            print(f"  [hub] exists: {path}")
            continue
        print(f"  [hub] downloading: {path} ...", flush=True)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        local = hf_hub_download(
            repo_id=REPO_ID,
            filename=path,
            repo_type="model",
            local_dir=".",
        )
        print(f"  [hub] ready: {path}")


if __name__ == "__main__":
    download_if_missing()
