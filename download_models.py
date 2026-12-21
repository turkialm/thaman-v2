"""
Download large model/data files from the HuggingFace Hub.
The Dockerfile runs this at image build time (files baked into the image, so a restart does not
re-download ~300 MB); app.py runs it again at startup, which only fetches files that are missing.

HUB_REVISION pins the hub commit: after uploading to the hub, set it to the new commit sha
(HfApi().model_info(REPO_ID).sha) — it also invalidates Docker's cached download layer.
tests/test_ledger_guards.py fails while the pin is behind the hub.
"""
import os
from pathlib import Path

REPO_ID = "Turki-Almurahhem/thaman-models"
HUB_REVISION = "bf150ef4ce26cfba5970b7327ff486d36ea85320"

FILES = [
    "models/thaman_stack.pkl",
    "models/riyadh_stack.pkl",
    "models/jeddah_stack.pkl",   # Jeddah Stack v1 (models/jeddah.py)
    "models/xgboost_model.json",
    "models/luxury_model.json",
    "models/meta.json",
    "models/riyadh_meta.json",
    "models/riyadh_stack_plots.pkl",        # hybrid: Riyadh plots model (v18 + time-adjusted price)
    "data/raw/nyc_coastline_pts.npy",
    "data/raw/nyc_bike_lanes.geojson",
    "data/processed/features.csv",   # NYC sales index for nearby lookup (84MB)
    "data/processed/features_riyadh.csv",  # Riyadh district stats — required for /predict/riyadh accuracy
    "data/processed/features_riyadh_v2.csv",  # district features the model was trained on (served from here)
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
        hf_hub_download(
            repo_id=REPO_ID,
            filename=path,
            repo_type="model",
            revision=HUB_REVISION,
            local_dir=".",
        )
        print(f"  [hub] ready: {path}")


if __name__ == "__main__":
    download_if_missing()
