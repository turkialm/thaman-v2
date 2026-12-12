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

## Saudi data review — 2026-12-12 (Riyadh focus)

### Found in our own data (fix before adding anything new)
| Finding | Evidence | Effect | Next step |
|---|---|---|---|
| Suhail renamed categories mid-2026: "شقة سكني" (525 deals 2025 Q3–2026 Q2) is not in `TYPE_MAP` | 346 of Q2 2026 apartments dropped (46%) | thinner apartment lags/medians for those quarters | add to TYPE_MAP, measure medians + PIT error before/after |
| "دور" (floor/duplex, 1,221 deals, growing: 549 in 2026 Q3) unmapped | median 160 m², 4,997 SAR/m² | unused evidence | test as apartment or villa proxy |
| Villa rows stop at 2025 Q3 (MOJ era, 140–220/quarter); Suhail labels only 3 villas ever | medians table | **served villa lags frozen at 2025 Q3** (5 quarters stale) | feed villa lags from Suhail "مبنى سكني" and measure |
| Suhail "مبنى سكني" (residential building, median 250 m², ~0.9M SAR, ~4,100–4,700 SAR/m²) behaves like MOJ villas; model saw only ~13 "building" training rows vs ~2,000 villa | PIT A/B on 2,219 building deals: scored as building 29.6%, as villa 29.5% overall; villa wins 2025 Q3 (32.7 vs 41.9%) when building lags didn't exist yet | label matters less than lag freshness | Feb 2027 retrain: consider training Suhail "مبنى سكني" as villa (candidate harness, 3 seeds) |

### External sources (ranked by expected value for Riyadh error)
| # | Source | What it adds | Access | Value |
|---|---|---|---|---|
| A1 | REGA sales indicators, Riyadh **by district** × quarter (avg SAR/m², area, contract count) — rega.gov.sa/en/open-data, rei.rega.gov.sa | official district price levels after MOJ stopped covering Riyadh city; cross-check Suhail; villa vs apartment split | open data (CSV per quarter); we hold 2024 Q1→2026 Q1 regional only | high |
| A2 | Ejar rents per district, last 12 months (rei.rega.gov.sa rental market) | rent level, price-to-rent per district; rent freeze since 2025-09-25 | portal (manual/browser) | high |
| A3 | civillizard/Saudi-Real-Estate-Data (GitHub, MIT code, MOJ terms on data) | MOJ district price indices 2018–2021, monthly aggregates, REGA regional sets, SAMA | git clone --depth 1 (~910 MB) | medium-high |
| A4 | Aqar.fm / Bayut / Wasalt listings with attributes (rooms, age, street width, facade, text) | structural features our deeds lack; IJACSA 2026 paper: location + Arabic keyword features on 19,971 Aqar listings | scrape (Apify actors exist) — asking prices, ToS check | medium-high |
| B1 | Policy events: White Land tax 10% (Apr 2025), north Riyadh 81.5 km² release (Apr 2025), rent freeze (2025-09-25), Tawazoun plots up to 84% below market | regime flags; may explain cheap-plot errors (41–49%) | news/official dates | medium |
| B2 | Riyadh Metro: full network open Jan 2025; Knight Frank: villas near stations +78% (Al Yarmuk) vs +22%; apartments +SAR 96/m² per 500 m closer | time-varying metro feature (we have static distances) | dates public; KF white paper | medium |
| B3 | SAMA monthly mortgages (contracts, avg loan; H1 2026 −21% contracts) | demand/credit macro per month | SAMA monthly bulletin PDFs | medium (city-wide only) |
| B4 | GASTAT REPI Q3 2026 (have), JLL/Knight Frank/CBRE quarterly (Riyadh apartments ~6.4k SAR/m² Q3 2026, −8.6% y/y) | external sanity benchmarks for monitoring | reports | low-medium |
| C1 | Census 2022 small-area population (GASTAT portal) | density per district | portal, unverified district level | low-medium |
| C2 | Microsoft building footprints (590k Saudi), Overture places Riyadh (source.coop) | built density, amenity richness | open | low-medium |
| C3 | MODIS/Landsat LST, air-quality stations (aqicn, NCEC), Riyadh Municipality open data, Balady permits (request), RER registration phases, Wafi off-plan | environment, supply pipeline | mixed / request | low |
| — | MOJ 2026 quarterly sets (e.g. HF HTouqan 2026 Q2) | **no Riyadh city after 2025 Q1** (moved to Real Estate Registry) | — | none for Riyadh |

### Research papers seen
- Predicting Housing Prices in Riyadh: ML vs hedonic, 2,997 units, 5 districts, Q3 2024 (Innovation in Statistics and Probability; RF R² 0.91).
- Predicting Apartment Prices from Arabic Online Listings in Saudi Arabia (IJACSA 17(10), 2026; 19,971 Aqar listings, keyword features, grouped CV).
- Application of AI for Predicting Real Estate Prices: Saudi Arabia (MDPI Electronics 2022; Aqar, 4 cities).
- Graph Neural Network models for real estate valuation in Saudi Arabia (KFUPM eprints).
- Knight Frank (2025) The value of access: Riyadh Metro and real estate.

### Error check on 2025 policy shocks + coverage gap (2026-12-12)
- Point-in-time deals 2025-07→2026-12 (bulk once). North Riyadh plots (centroid lat > 24.78) sell below prediction from 2026 Q2 (−9.6 / −6.9 / −4.7%) while the rest sell above (+7.6 / +6.1 / +8.1%); same in the Tawazoun districts. Near metro (< 1 km) plots/buildings +14–15% bias (level only, no pre-period). White-land-tax districts' building bias (+32–47%) is confounded with missing building history: inconclusive.
- Walk-forward zone × type offsets (NYC-style calibration) do not help: 21.86 → 21.58% at best, plots worse (18.7 → 19.4%). Bias flips faster than one quarter of evidence; dispersion dominates. Not adopted.
- **Coverage gap: 87 of 163 training districts have zero Suhail deals** (registry not yet rolled out there: Al-Olaya, Al-Malaz, Al-Wurud, King Fahd, Al-Rawdah, Hittin, Al-Nakhil, ...), so their district × type lags are frozen at ≤ 2025 Q3. Not a naming issue (normalised matching finds none). MOJ open data still covers them to 2026 Q2 (Riyadh city 6,371 deals 2025 Q2 → 1,676 2026 Q2 → 1 in Q3) but has no property type (only residential/commercial). The monitor benchmark samples Suhail deals only, so it cannot see these districts.
- Tested fix for the gap (validation in Suhail districts, same 3,887 PIT deals 2025 Q4→2026 Q4): fresh typed lags 28.61% MedAPE; lags frozen at 2025 Q3 32.91% (staleness costs ~4.3 pp, 9 pp by 2026 Q4); frozen × district pooled residential trend (MOJ-like, untyped) 32.97% plain / 32.94% size-banded → **no gain, rejected**. The fresh-vs-frozen gap is per-type level change (and the MOJ→Suhail source switch), not a district-wide trend. Untyped MOJ cannot refresh the 87 districts; typed recent data is needed: REGA district × type averages (rei.rega.gov.sa, Nafath login → manual pull or data request) or registry data once those districts move. Script: scratchpad carry_ab.py (not kept).
- Policy features through the candidate harness (2026-12-12, 3 seeds, identical 2026 holdout, base = accepted `leakfix,typedfill` 15.42%, reproduced per seed): `metroopen` (metro_open_1km) 15.67% ± 0.50, `landpolicy` (north × post land release, WLT zones × post Aug 2025, Tawazoun × post Q4 2025) 15.68% ± 0.18, OOF worse for both → rejected (EXPERIMENTS.csv). Training has only 1–3 post-event quarters; recheck after the Feb 2027 retrain adds 2026.
- **REGA REI platform terms (2026-12-13):** §8 forbids copying, downloading or derivative works from platform content without REGA's written approval, so the planned manual dashboard pull is dropped. A data request (Arabic + English) is drafted in `docs/data_requests/rega_district_indicators_request.md`, with the validation plan for when the data arrives. Xmap's free sample needs an account in the user's name (the user's call).
- **Reruns after the L-33 scraper fix (2026-12-13):** trainer harness identical per seed (trainer inputs are a frozen snapshot: rebuild them before the Feb 2027 retrain); policy flags stay rejected. "دور" (3,545 deals now) still rejected: as apartment 20.95 → 21.93%, as building 29.29 → 29.45%. Missing-cell fallbacks (482 deals): apartments nearest-district 38.1 → 20.0% but n = 22 (bar ~50: wait); plots ratio (served, L-32) 35.8 vs nearest 31.7%, reversing the frozen-data order (60.0 vs 67.5): small-sample noise, L-32 kept; buildings ratio 32.6 → 31.3% with bias +10.7 → +12.8%: not adopted.
- **Retrain on the full scrape (2026-12-13, candidate harness, 3 seeds):** trainer flags `fullholdout` / `fullscrape` (Suhail rows from `data/raw/suhail_riyadh_tx_combined.csv`; default path unchanged, 15.42% reproduced). The 2026 holdout grows 479 → 978 rows. `fullscrape` 14.73% vs live v14 14.73% on the same rows and inputs; `fullholdout` 15.15% vs 15.09%. No retrain gain: the improvement is the fresher lag inputs, which v14 already serves after L-33. Keep v14. Honest live figure on the larger holdout: 14.73% MedAPE (R² 0.769). Next retrain baseline: `leakfix,typedfill,fullscrape` on the 978-row holdout.
