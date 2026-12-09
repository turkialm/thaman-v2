# New data — added 2026-12-09

Fresh pulls to update THAMAN. Nothing here is used by the live models until we
retrain. Status: ✅ collected · 🚩 FLAGGED (needs manual download) · ⏳ in progress

| # | City | Dataset | Source | Old copy | New coverage | Status | File |
|---|---|---|---|---|---|---|---|
| 1 | Riyadh | MOJ deed transactions (Suhail) | api2.suhail.ai (`scripts/fetch_suhail_transactions.py`, page bug fixed) | 33,441 · 2025-06-20→2026-06-15 | 41,760 · 2025-12→2026-12-07 (+2,846 recovered by fix) | ✅ | `riyadh/suhail_riyadh_tx_2025-12_2026-12.csv`, combined 57,145: `riyadh/suhail_riyadh_tx_combined_2025-06_2026-12.csv` |
| 2 | NYC | Citywide Rolling Calendar Sales | data.cityofnewyork.us `usep-8jbt` | train ends 2026-01-31 | 82,803 · 2025-11-01→2026-10-31 (52,542 > $10k); no lat/lon → join PLUTO by borough/block/lot | ✅ | `nyc/nyc_rolling_sales_2025-11_2026-10.csv` |
| 3 | NYC | PLUTO | Socrata `64uk-42ks` | 25v4 | 26v3 · 858,312 lots | ✅ | `nyc/pluto_26v3.csv` |
| 4 | NYC | NYPD complaints, current year | Socrata `5uac-w243` | to ~2026-03 | 2026 YTD · 427,038 | ✅ | `nyc/nypd_complaints_2026_ytd.csv` |
| 5 | NYC | 311 noise | Socrata `erm2-nwe9` | 2024-11-29→2026-03-07 | 2026-03-08→now | ⏳ | `nyc/noise_311_2026-03_2026-12.csv` |
| 6 | NYC | 311 livability (dirt, rodent, heat) | Socrata `erm2-nwe9` | undated | 2025-12→now | ⏳ | `nyc/livability_311_2025-12_2026-12.csv` |
| 7 | NYC | DOB permits (A1/A2/NB) | Socrata `ipu4-2q9a` | to 2026-03 | 2026-03→now | ⏳ | `nyc/dob_permits_2026.csv` |
| 8 | NYC | 30-yr mortgage rate | FRED `MORTGAGE30US` | to 2026-03-05 | to 2026-12-03 (7.21%) | ✅ | `nyc/mortgage_rates_MORTGAGE30US.csv` |
| 9 | Riyadh | Haraj asking prices | haraj.com.sa (`scripts/scrape_saudi_listings.py`) | 2026-05-18 (also unused 2026-08-12) | 2026-12-09 scrape · 1,770 listings | ✅ | `riyadh/saudi_listings_haraj_20261209.csv` |
| 10 | Riyadh | OSM places: mosques 2,245 · schools 467 · malls 94 · hospitals 133 · parks 575 | Overpass API | 2026-05 | 2026-12-09 | ✅ partial: malls/parks/hospitals queried narrower than original, don't swap blindly | `riyadh/riyadh_*_osm_20261209.csv` |
| 11 | NYC | ACS 5-yr tract income + population | api.census.gov | ACS 2020 | ACS 2024 | 🚩 API now needs a free key | — |
| 12 | Riyadh | GASTAT Real Estate Price Index | stats.gov.sa | ends 2024 Q4 | 2025 Q1→2026 Q3 | ✅ tables 2023 Q4→2025 Q3 (open.data.gov.sa, GASTAT org) + Q3 2026 PDF. + user Excel 2025 Q1→2026 Q3 (sheet 3 = by region incl. Riyadh) → complete 2023 Q4→2026 Q3 | `riyadh/gastat_rei/`, `riyadh/gastat_RPI_Q3_2026_EN.pdf` |
| 13 | Riyadh | **MOJ sale deeds, all KSA, every quarter** | open.data.gov.sa (MOJ org; browser session — portal blocks scripts) | 7 small Riyadh extracts (2024 Q2 missing) | **27 quarters 2020 Q1→2026 Q3 · 1,504,731 deals · 334,493 Riyadh city** | ✅ NOTE: Riyadh city disappears from MOJ files after 2025 Q1 (2026 Q3 = 1 deal) — Riyadh deeds moved to the Real Estate Registry. Suhail (#1) covers Jun 2025→Dec 2026, so MOJ 2020→2025 + Suhail = no gap | `riyadh/moj_sales_official/moj_sales_YYYY_Qn.csv` |
| 14 | Riyadh | Bayut asking prices | bayut.sa | 2026-05 | — | 🚩 no scraper in repo | — |
| 15 | Riyadh | Metro / bus network | Riyadh open data | 2024 | metro fully open | 🚩 low priority | — |

| 16 | Riyadh | REGA sales indicators 2024 Q1→2026 Q1 (**fills missing 2024 Q2**) + rental indicators (Ejar) 2025 Q1→2026 Q1 | open.data.gov.sa, REGA org | none | new | ✅ | `riyadh/rega_riyadh/` |
| 17 | Riyadh | KAPSARC price indices 2014–2024 | same GitHub mirror | partial | new | ✅ | `riyadh/moj_open_data_github/kapsarc/` |

## Candidate NEW data (not in the project yet)

| Idea | City | Why it may help | Source | Effort |
|---|---|---|---|---|
| **MOJ deed history 2020→2026 (~330k Riyadh deals)** | Riyadh | Training rows ~5.5k → potentially 100k+; long price history per district; better time lags | GitHub mirror (#13) | Medium: clean, map district names, dedupe vs Suhail |
| **REGA/Ejar rents by district** | Riyadh | Rent level + price-to-rent ratio per district | #16, rei.rega.gov.sa rental market | Low |
| **DOF assessed market value per lot** | NYC | Strong official value signal per BBL (check leakage: use previous year's roll only) | NYC Open Data "Property Valuation and Assessment" / DOF FY2027 roll | Medium |
| Flood Vulnerability Index + building elevation by BBL | NYC | Finer flood risk than flood zone flag | NYC Open Data (FVI; DCP building elevation) | Low |
| Heat Vulnerability Index by NTA | NYC | Neighbourhood quality signal | NYC Open Data / DOHMH | Low |
| Megaproject distances (King Salman Park, KAFD, Diriyah, New Murabba, Expo 2030, Sports Boulevard) | Riyadh | Price premium near Vision 2030 projects | coordinates from official sites/OSM | Low |
| New OSM categories: gyms, pharmacies, cafes, universities, clinics, cinemas | Riyadh | Amenity richness (`scripts/fetch_riyadh_qol_osm.py` already written, never run) | Overpass | Low |
| Building footprints/heights density | both | Urban density | Overture Maps buildings | Medium |
| Night-time lights (VIIRS) | both | Economic activity proxy | NASA Black Marble | Medium |

## Dead ends (checked 2026-12-09)
- Riyadh Municipality ArcGIS (maps.alriyadh.gov.sa, incl. RCRC Structure Plan, parcels) — needs login token.
- open.data.gov.sa "real-time APIs" page — National Address / Wathq / deed APIs are paid or government-only; GASTAT + SAMA have no usable public API for REI/mortgage series.

## Applied to the app (display-only layers, models untouched — user chose NO retrain) 2026-12-09
- Riyadh activity heatmap: `data/raw/suhail_riyadh_quarterly.csv` rebuilt from combined Suhail (now to 2026 Q4).
- Riyadh listings layer: `data/raw/saudi_listings_haraj_20261209.csv` (Dockerfile COPY switched; May file kept locally for training).
- NYC sales heatmap: `data/raw/sales_geocoded.csv` 229,599 → 291,439 rows (+61,840 sales Feb→Oct 2026, located via PLUTO 26v3; 16,896 condo units at block centre). Hub upload needed for the live Space.
- 117 tests pass → model inputs/predictions unchanged.
