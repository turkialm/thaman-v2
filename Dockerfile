FROM python:3.12-slim

# Only system library needed: OpenMP runtime for XGBoost/LightGBM. GDAL, GEOS and PROJ come bundled in the
# pyogrio/shapely/pyproj wheels, and every package installs from a binary wheel (no compilers).
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies (cached layer)
# requirements.txt is a lock (exact versions of the tested local env) compiled from requirements.in;
# uv installs it several times faster than pip.
COPY requirements.txt .
RUN pip install --no-cache-dir uv==0.12.* && uv pip install --system --no-cache -r requirements.txt
# Hub files (~300 MB) baked at build time: a restart starts without downloading them.
# The layer is rebuilt when download_models.py (its pinned HUB_REVISION) changes.
COPY download_models.py download_models.py
RUN python download_models.py && rm -rf .cache

# Copy application code and runtime data
COPY api/             api/
COPY models/scorer.py models/scorer.py
COPY models/stack_shap.py models/stack_shap.py
COPY models/conformal.py models/conformal.py
COPY models/jeddah.py   models/jeddah.py
COPY models/jeddah_meta.json models/jeddah_meta.json
COPY frontend/        frontend/
COPY app.py           app.py

# Static data files (small — not on HF Hub)
COPY data/raw/nta_boundaries.geojson             data/raw/nta_boundaries.geojson
COPY data/raw/airbnb_listings.csv                data/raw/airbnb_listings.csv
COPY data/raw/MTA_Subway_Stations_20260308.csv   data/raw/MTA_Subway_Stations_20260308.csv
COPY data/raw/mta_bus_stops.csv                  data/raw/mta_bus_stops.csv
COPY data/raw/parks_with_coords.csv              data/raw/parks_with_coords.csv
COPY data/raw/schools.csv                        data/raw/schools.csv
COPY data/raw/elementary_schools.csv             data/raw/elementary_schools.csv
COPY data/raw/mortgage_rates.csv                 data/raw/mortgage_rates.csv
COPY data/raw/metro-stations-in-riyadh-by-metro-line-and-station-type-2024.geojson  data/raw/metro-stations-in-riyadh-by-metro-line-and-station-type-2024.geojson
COPY data/raw/bus-stops-in-riyadh-by-bus-route-direction-and-shelter-type-2024.geojson  data/raw/bus-stops-in-riyadh-by-bus-route-direction-and-shelter-type-2024.geojson
COPY data/raw/traffic-intersections-by-main-street-and-cross-street-2024.geojson  data/raw/traffic-intersections-by-main-street-and-cross-street-2024.geojson
COPY data/raw/commercial-services-by-category-sub-municipality-and-district-2024.geojson  data/raw/commercial-services-by-category-sub-municipality-and-district-2024.geojson
COPY data/raw/air-quality.csv                    data/raw/air-quality.csv
COPY data/raw/riyadh_mosques.csv                 data/raw/riyadh_mosques.csv
COPY data/raw/riyadh_malls.csv                   data/raw/riyadh_malls.csv
COPY data/raw/riyadh_schools.csv                 data/raw/riyadh_schools.csv
COPY data/raw/riyadh_hospitals.csv               data/raw/riyadh_hospitals.csv
COPY data/raw/riyadh_parks.csv                   data/raw/riyadh_parks.csv
COPY data/raw/rcrc_entertainment.csv             data/raw/rcrc_entertainment.csv

COPY data/processed/riyadh_district_polygons.geojson  data/processed/riyadh_district_polygons.geojson
COPY data/processed/riyadh_market.json  data/processed/riyadh_market.json
COPY data/processed/conformal_riyadh.json  data/processed/conformal_riyadh.json
COPY data/processed/conformal_nyc.json  data/processed/conformal_nyc.json
COPY data/processed/monitor_benchmark.json  data/processed/monitor_benchmark.json
COPY data/processed/nyc_nta_feature_stats.json  data/processed/nyc_nta_feature_stats.json
COPY data/processed/nyc_market_calibration.json  data/processed/nyc_market_calibration.json
COPY data/processed/nyc_unit_comps.json  data/processed/nyc_unit_comps.json
COPY data/processed/riyadh_size_adjustment.json  data/processed/riyadh_size_adjustment.json
COPY data/processed/riyadh_index_rollforward.json data/processed/riyadh_index_rollforward.json
COPY data/processed/riyadh_accuracy.json data/processed/riyadh_accuracy.json
COPY data/processed/riyadh_timeadj_plots.json data/processed/riyadh_timeadj_plots.json
COPY data/processed/nta_simplified.geojson        data/processed/nta_simplified.geojson
COPY data/processed/district_centroids.csv        data/processed/district_centroids.csv
COPY data/processed/scatter_nyc.json              data/processed/scatter_nyc.json
COPY data/processed/scatter_riyadh.json           data/processed/scatter_riyadh.json
COPY data/processed/asking_price_spreads_nyc.json data/processed/asking_price_spreads_nyc.json
COPY data/processed/nta_layer_stats.json         data/processed/nta_layer_stats.json
COPY data/processed/coverage_outline_nyc.geojson data/processed/coverage_outline_nyc.geojson
COPY data/processed/coverage_outline_riyadh.geojson data/processed/coverage_outline_riyadh.geojson
COPY data/processed/coverage_outline_jeddah.geojson data/processed/coverage_outline_jeddah.geojson
COPY data/processed/jeddah_districts.geojson     data/processed/jeddah_districts.geojson

# Create model dirs so download_models.py can write into them at runtime
RUN mkdir -p models data/raw data/processed

# Run as an unprivileged user (uid 1000, the Hugging Face Spaces convention). The files baked above stay
# root-owned and read-only to it; only the folders a missing hub file would be downloaded into are its own
# (not chown -R: that would copy every baked file into a new layer). Caches go to /tmp.
RUN useradd -m -u 1000 user && chown user:user /app /app/models /app/data /app/data/raw /app/data/processed
ENV HOME=/home/user MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba HF_HOME=/tmp/hf \
    THAMAN_RATE_LIMIT=120
USER user

# Hugging Face Spaces requires port 7860
EXPOSE 7860

# app.py downloads models from HF Hub at startup, then launches uvicorn
CMD ["python", "app.py"]
