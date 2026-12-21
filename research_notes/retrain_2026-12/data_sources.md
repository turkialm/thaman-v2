# Extra Riyadh data for the retrain — what we can pull, what we can scrape (16 Dec 2026)

The goal is to fix the two weak points in the Riyadh model: deeds that have **no property type** (villas recorded as plots), and **stale districts** (no recent same-type sale).
Every row below was checked against the site's own terms or robots.txt on 16 Dec 2026, unless it says "not checked".

## A. Data we can pull legally (open licence or already in use)

Ranked by the accuracy gain we expect for the Riyadh model.

| # | Source | What it adds | Coverage / grain | Has property type | Licence / terms | How to pull | Status |
|---|---|---|---|---|---|---|---|
| 1 | **Suhail** (api2.suhail.ai, already used in the repo) | Deal-level sales with type, parcel and block numbers | Riyadh, 2025-06 → 2026-06, deal level (~57k on the Mac, 15k sample in the repo) | **Yes** (أرض، مبنى سكني، شقة، دور...) | **Terms not found online.** Neither suhail.ai nor its app pages publish terms, so reuse is unverified | Already pulled by the repo | Main training source for the type labeller. **Risk:** ask Suhail for written OK or a data subscription before commercial launch |
| 2 | **MOJ deeds 2023 Q1–Q3** (open data via civillizard mirror) | 32.7k Riyadh-city deeds **with type** (apartment / plot / villa) | Riyadh city, deal level | **Yes** for these 3 quarters only | KSA Open Data License: free, redistribution and derived works allowed, cite MOJ | Downloaded: `data/moj_sales_typed/` | ✅ Have it. Teaches apartment vs plot. Villas hardly appear (79), confirming that villas are recorded as plots |
| 3 | **REGA sales indicators**, district × type × quarter | Type shares and type psqm per district | District level 2024Q1–2025Q3; city level only for 2025Q4–2026Q1 | **Yes** | KSA Open Data License | Downloaded: `data/rega_sales_district_type/` (already in repo as `riyadh_typed_aggregates.csv`) | ✅ Have it. Used to check the type labeller and to bridge MOJ→Suhail in the time index |
| 4 | **MOJ deeds 2020–2025** (all quarters) | ~324k Riyadh deeds, no type | Deal level; Riyadh city stops after 2025 Q1 (moved to the Real Estate Registry) | No (only 2023) | KSA Open Data License | Mac already has the official files; the cloud test used the mirror | ✅ Have it. Gets a type from the labeller (script 02) and feeds the time index |
| 5 | **REGA rental indicators (Ejar)**, district × type | Rent per m² by district and type → yield signal | 2025Q1–2026Q1 | Yes | KSA Open Data License | Downloaded: `data/rega_rental/` (repo has `riyadh_rents_district.csv`) | ✅ Have it |
| 6 | **GASTAT real-estate price index + KAPSARC indices** | Type-level price trend (villas −7.7% y/y, plots +4.9%, Q3 2026) | National/region, quarterly, 2014–2026 | By type | Open (GASTAT / KAPSARC open data) | Downloaded: `data/indices/`; Mac has REPI up to 2026Q3 | ✅ Have it. Used to sanity-check the time index |
| 7 | **OpenStreetMap** (Geofabrik extract or Overpass) | Schools, hospitals, malls, mosques, roads, density of POIs per district | Point level | n/a | **ODbL**: commercial use allowed with attribution; share-alike only on the derived database if published | Mac: download Saudi extract from Geofabrik (proxy blocks it from this cloud) | To pull on the Mac. Low to medium gain (the model already has many location features) |
| 8 | **Building footprints and height**: GHSL built-up and height (CC BY 4.0), Microsoft footprints and Overture buildings (ODbL) | Built density and height per district → separates built areas from empty plots | 100 m grid (GHSL); building level (MS/Overture, no Riyadh heights) | n/a | Open licences above | Mac downloads (blocked from this cloud) | To pull on the Mac. Medium gain for the plot vs built question |
| 9 | **VIIRS night lights** | Development intensity change over time | ~500 m grid, monthly | n/a | Open (NOAA/EOG, free registration) | Mac | Optional |
| 10 | **Balady open data** (permits, approved subdivision plans, numbered properties) | New construction per district → where plots are turning into villas | Annual, city/district | Partly | Balady/national open-data licence (CC with attribution) | Balady open-data API; the mirror we checked had no Riyadh permits | To try on the Mac. Format not verified |
| 11 | **Riyadh Metro stations 2025** (RCRC open data) | Updated metro distance | Station points | n/a | Open | Mac (blocked from cloud); repo has 2024 stations | Small gain |
| 12 | **Census 2022** housing type and building material | District housing mix | Census areas | Yes (housing type) | Open (GASTAT) | Downloaded: `data/census/` | Small gain |

Not useful: Google Open Buildings Temporal (no Saudi coverage), MOJ "operations" files (city level only), Riyadh Amanah's own data-sets page (only parks, roads and assets), Mendeley cfg5mpgxcv (Amman, not Riyadh).

## B. Paid or permission-based (legal, but needs Turki's step)

| Source | What it adds | Terms | What Turki would need to do |
|---|---|---|---|
| **REGA indicators platform (rei.rega.gov.sa)**, live deals and deals search | Every deed, all types, updated daily, district level | Terms §8: copying, downloading and derived works are forbidden **except with the Authority's written approval** | Send REGA a data request (draft already in the repo: `docs/data_requests/rega_district_indicators_request.md`). Biggest single gain if approved |
| **xMap.ai Saudi transactions** | 54k Riyadh-city typed deeds, 2025-09 → 2026-11, with parcel numbers and coordinates | Commercial licence, from about USD 1,000 per city per month; 5,000-row free sample | Decide whether to buy or ask for the sample. Looks like the same registry data Suhail shows |
| **Real Estate Registry business portal (business.rer.sa)** | Registry reports and dashboards for institutions | No open data or API published | Ask RER about an institutional data agreement |
| **Suhail subscription / written OK** | Makes source #1 safe for commercial use | Terms not published | Ask Suhail directly |
| **Property Finder API** | Listings (asking prices) | API is for approved customers and partners; its API terms forbid using it for competitive analysis or a competing platform | Not a fit for THAMAN |

## C. Can we scrape it? (checked 16 Dec 2026)

| Site | robots.txt | Terms of use | API / bulk export | Verdict |
|---|---|---|---|---|
| **Haraj** | — | Forbids scraping (checked earlier) | No | ❌ Not allowed |
| **Bayut.sa** | Blocks `/riyadh-region/`, property details, search and `/api/` for all bots | §8 forbids robots, spiders and crawlers, extracting data, building a database from the platform, and commercial use without permission | No | ❌ Not allowed |
| **Property Finder (SA)** | Blocks search, filters and transactions pages | Forbids any automated tool to "access, retrieve, scrape, or index" and building a property database | Partner API only, with a ban on competitive use | ❌ Not allowed |
| **Aqar (sa.aqar.fm)** | Blocks search, map, district, city and all listing-category pages, and `/graphql` | General terms are not published on the web (app terms only); help pages refer to "general Terms of Use" without a link | No | ❌ Treat as not allowed: robots.txt blocks every page a scraper would need |
| **Wasalt** | Allows listing pages (blocks `/search`) | Its llms.txt allows extracting **public listing content for non-commercial use only**, at low frequency, with "Source: Wasalt.sa"; resale, redistribution and "automated replication" are forbidden | No | ⚠️ Only for non-commercial research. THAMAN is a commercial product, so not for training without Wasalt's written permission |
| **DealApp** | not checked | Forbids "automated scraping" and copying or extracting content | No | ❌ Not allowed |
| **REGA rei.rega.gov.sa** (deals pages) | — | Forbids copying, downloading and derived works without written approval | No public API | ❌ Not without written approval (see B) |
| **REGA / Ejar / Sakani / Balady / Riyadh Amanah portals** | — | Government portal terms: content for personal, non-commercial use; no heavy automated load; Riyadh Amanah forbids copying or derived works for commercial use without written permission | Their **open data** sections are the allowed route (section A) | ❌ Don't scrape the portals; ✅ use their open datasets |
| **MOJ live deals page** (moj.gov.sa) | unreachable from here | — | Open data files instead | ✅ Use the open-data files (section A #2, #4) |
| **Google Maps** | — | Maps Platform terms forbid scraping and limit storing Places data | Paid Places API with caching limits | ❌ Not for building a training table. Use OSM instead |
| **OpenStreetMap** | — | ODbL; Overpass asks for moderate use | Geofabrik extracts, Overpass | ✅ Allowed (section A #7) |
| Third-party scraper services (Apify actors for Aqar, Bayut, Wasalt, Property Finder) | — | Buying their output doesn't change the source sites' terms | — | ❌ Not allowed for the same reasons |

**Bottom line on scraping:** none of the big listing sites allows scraping for a commercial model. Listings are also asking prices, not sale prices, so they would help less than the deed data we already have. The legal routes with the biggest gain are a written approval from REGA for the indicators platform, a paid feed (xMap), or a written OK or subscription from Suhail.

## D. What the retrain uses now
- Deeds: MOJ 2020–2025 (type from the labeller) + MOJ 2023 typed + Suhail typed → `01_build_deals.py`
- Type labeller trained on Suhail + MOJ 2023 → `02_type_labeller.py`
- Time index by type and area ring, linked across sources with REGA cells → `03_time_index.py`
- Time-adjusted district price feature (no leakage) → `04_time_adjusted_features.py`
- On the Mac, if time allows: OSM POIs and GHSL built density as extra district features (separate experiment)

## Sources checked
- Bayut terms: https://www.bayut.sa/ar/terms.html
- Property Finder terms (incl. Saudi entity): https://www.propertyfinder.com/?p=1828
- Wasalt robots and llms.txt: https://wasalt.sa/robots.txt, https://wasalt.sa/llms.txt
- Aqar robots: https://sa.aqar.fm/robots.txt; Aqar help: https://help.aqar.fm/en/articles/7957115-bookings-terms-of-use
- DealApp terms: https://dealapp.sa/en/policies-terms/POLICIES_TERMS_OF_USE
- REGA indicators terms: https://rei.rega.gov.sa/en/terms-and-conditions; REGA open data: https://rega.gov.sa/البيانات-المفتوحة/
- Riyadh Amanah terms: https://alriyadh.gov.sa/en/content/terms-of-use; open data: https://www.alriyadh.gov.sa/en/content/government-open-data, https://www.alriyadh.gov.sa/en/data-sets
- Balady terms: https://balady.gov.sa/en/about-balady/policy/terms-use
- Open data licence (MOJ/REGA mirror, the files in data/ come from it): https://raw.githubusercontent.com/civillizard/Saudi-Real-Estate-Data/main/LICENSE-DATA.md
- xMap catalog: https://www.xmap.ai/data-catalogs/saudi-arabia-real-estate-transactions
- Real Estate Registry: https://rer.sa/en
- OSM licence: https://www.openstreetmap.org/copyright
