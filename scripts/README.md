# scripts/

Run every script from the repository root (`python scripts/<folder>/<name>.py`); paths inside are relative to it.

| Folder | What lives there |
|---|---|
| `refresh/` | Quarterly no-retrain refreshes: `quarterly_refresh_riyadh.py`; `quarterly_refresh_nyc.py` is frozen since 2026-12-16 (exits unless `--unfreeze`) (they call the scripts below in order) |
| `serving_fits/` | Tables the live API reads, fitted after a model or data change: ranges (`fit_conformal_*`), NYC market calibration, NYC apartment comparables, Riyadh size adjustment, Riyadh serving lags |
| `monitoring/` | Weekly accuracy monitor and its benchmark, sanity sweep, prediction validation |
| `data_nyc/` | NYC data preparation: condo-sale repair, NTA layer/feature stats, historic feature builds (v7/v11/v12) |
| `data_riyadh/` | Riyadh data: Suhail deals fetch/aggregation, deals + market tables, district polygons, listings scrapers, feature engineering |
| `ui_checks/` | UI quality gates: `identity_proof.py` (both cities render the same components), `check_contrast.py` (WCAG AA), deck screenshots, icon set build |
| `figures/` | Report/dashboard figures and scatter data |
| `experiments/` | Rejected experiments kept for the record (see each docstring) |
| `archive/` | Retired tooling. `retrain.sh` retrained NYC on a schedule; NYC is frozen, do not reactivate |

Scripts that import each other add their folder to `sys.path` explicitly.
