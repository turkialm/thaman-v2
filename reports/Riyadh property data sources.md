# REGA's dashboard holds the missing villa prices

> **Later findings (2026-12-13, added after this report):**
> - REGA's indicators platform terms (§8) forbid copying, downloading or derivative works without REGA's written approval. The dashboard is not used; a data request is drafted in `docs/data_requests/rega_district_indicators_request.md`.
> - Xmap's 5,000-row sample is a public download (no account). It exposed a THAMAN bug: our Suhail scraper scanned only part of the neighbourhood-ID range and missed 87 districts (ledger L-33, fixed and deployed).
> - Policy-shock and metro-opening features were tested through the 3-seed harness and rejected (`docs/EXPERIMENTS.csv`).

The source most likely to improve THAMAN's Riyadh model is not new. It is a second measurement of the same thing the model already uses. REGA's Real Estate Indicators platform (rei.rega.gov.sa) computes **average price per m² by district × asset type × period for Riyadh**, and its asset types include villas, duplexes and floors ([REGA methodology](https://rei.rega.gov.sa/en/methodologies/standard-indicator)). That is the model's main input, with the villa label that the registry-era deal feeds lack. The catch is access. Deal-level views need a Nafath login, there is no export or API, and REGA's bulk district files stop at **Q4 2024** ([REGA open data](https://rega.gov.sa/en/open-data/lates-open-data/?page=3)).

After 2025 Q1 there is no free per-deal file for Riyadh city. Suhail, which THAMAN already uses, can be cross-checked and backfilled with **Xmap** (registry deeds from 2025-09-08 to 2026-11-29, 54,005 Riyadh rows, SAR/m², a free 5,000-row sample) ([Xmap](https://www.xmap.ai/data-catalogs/saudi-arabia-real-estate-transactions)). Both use "residential building", not "villa".

For drivers, the strongest additions are dated policy shocks rather than more static spatial layers:

- March 2025: land release
- May–August 2025: White Land Tax tiers
- September and December 2025: Tawazoun capped-price plots
- 25 September 2025: five-year rent freeze

These matter because THAMAN's earlier test of 30 extra static district features (megaproject distances, OSM amenities, rents) gave no gain. The literature backs THAMAN's honest **16–22% out-of-time MedAPE**. No peer-reviewed Saudi study reports out-of-time error. The closest MOJ-based benchmark is a random-split median error of 25.7%. The only stricter test found (a held-out city) raised MAPE from 7.0% to 20.2% ([Baqasah 2026](https://thesai.org/Downloads/Volume17No10/Paper_44-Predicting_Apartment_Prices_from_Arabic_Online_Listings_in_Saudi_Arabia.pdf)).

## Post-2025 sale prices exist only as dashboards, paid feeds and press figures

Riyadh city deeds have been moving from MOJ to the Real Estate Registry (rer.sa) district by district. REGA started registry work in 166 Riyadh districts and added 18 more from 23 November 2025 ([Al Arabiya](https://www.alarabiya.net/aswaq/realestate/2025/11/12/العقار-السعودية-تعلن-بدء-اعمال-السجل-العقاري-لـ-18-حيا-بمنطقة-الرياض)). That fits the gap THAMAN found: MOJ files that stop covering Riyadh city. MOJ still publishes totals, about 52,611 Riyadh-region deals worth SAR 87.7bn in 2025 ([Al-Watan](https://www.alwatan.com.sa/article/1176707)). No public per-deal file from rer.sa or SREM was found. An SREM API host exists ([SREM guide](https://prod-srem-business-api-srem.moj.gov.sa/api/v1/Download/DownloadGuide)), but its scope was not checked.

Registry deals therefore reach the public in three ways.

**REGA's own outputs.** The rei platform is updated daily. It excludes districts with too few deals (the "fewer than 6" rule is second-hand) and reports **means, not medians**, so its numbers need calibrating against THAMAN's Suhail medians before use as a feature. REGA's monthly bulletins split Riyadh residential sales into land, apartment, villa, duplex and floor. For example, July 2026 shows SAR 15.68bn across 7,670 deals ([Argaam](https://www.argaam.com/ar/article/articledetail/id/1930794)). These give counts and values, not prices per m². REGA also gave figures directly to Al-Eqtisadiah: Riyadh **villas fell 13.4% year on year in Q2 2026**, land fell 5.1% and apartments rose 0.6% ([Aleqt](https://www.aleqt.com/العقارات/أسعار-الفلل-في-الرياض-تتراجع-134-والأراضي-51-12289)). That is the only official 2026 villa price signal found, and it is what a villa calibration should aim for.

**Commercial resellers.** Xmap sells one row per deed with neighbourhood, coordinates, parcel, type, area and SAR/m², from USD 1,000 per city per month. It does not explain why it starts in September 2025, so it does not fill the Q2–Q3 2025 gap. Raghdan publishes free district medians for 221 districts through 2026 Q2, built from 334,493 deals. It has no type split, and the same page shows contradictory values for the same district (Al-Ulaya 10,470 vs 11,731) ([Raghdan](https://raghdan.sa/ar/market/%D8%A7%D9%84%D8%B1%D9%8A%D8%A7%D8%B6/?page=4)). Treat it as a rough cross-check only.

**Consultancies.** These give a handful of district points for validation. Knight Frank's H1 2025 figures include Al-Sahafa villas at 8,050 SAR/m² (+24%), Al-Narjis villas at 8,750 (+17%) and Al-Taawun apartments at 9,470 (+32%). Citywide, villas were 5,470 and apartments 6,175 ([Argaam](https://www.argaam.com/en/article/articledetail/id/1840590)). Cavendish Maxwell puts Q3 2025 at villas 5,500 and apartments 6,160 ([Arab News](https://www.arabnews.pk/node/2627654)).

The villa problem has a structural cause. REGA's internal categories include "villa", but the deed feeds that third parties receive use "residential building / apartment / land". The civillizard mirror's documentation agrees: MOJ's property-class column carries only the sector, and a land-vs-built split exists only in the 2023 Q1–Q3 MOJ sales and in REGA's indicator files ([civillizard README](https://raw.githubusercontent.com/civillizard/Saudi-Real-Estate-Data/main/README.md)). There are two ways to get villa prices back:

1. Pull REGA's villa district averages for 2025–26 by hand or through a formal request.
2. Infer villas from Suhail "مبنى سكني" (residential building) deeds using plot size (roughly 200–900 m²) and district zoning. Then check that the inferred monthly villa counts track REGA's bulletins.

The second option is a working assumption. It is not an official definition.

## Rents and listings carry the attributes deeds lack, at a cost

REGA's rental indicators, built on Ejar contracts, are the official district × unit-type rent source. They give average rent per unit and contract counts, monthly, but only as interactive views over a rolling 12-month window, with no download found ([REI](https://rei.rega.gov.sa/en)). Two problems limit them as a price driver:

- **Rents are per unit, not per m².** Converting them needs an assumed unit size.
- **The rent freeze.** Since 25 September 2025, rents inside Riyadh's urban boundary are frozen for five years. Vacant units are pinned to their last Ejar rent ([Argaam](https://www.argaam.com/en/article/articledetail/id/1853870); [Saudi Gazette](https://saudigazette.com.sa/article/655270)).

So any price-to-rent ratio from 2025 Q4 onward reflects regulation, not market clearing. THAMAN should use rents dated before the freeze as a static district feature, flag a structural break at 2025 Q4, and not feed post-freeze rents in as a live signal.

Listings are the only route to the structural attributes that move prices within a district. **Aqar.fm** is the only platform with street width and facade direction. It also has coordinates, area, rooms, age, floor and Arabic description text. In the one recent peer-reviewed use, location features cut MAE from 134,218 to 73,645 SAR, and building text cut it a further 4.9% ([Baqasah 2026](https://thesai.org/Downloads/Volume17No10/Paper_44-Predicting_Apartment_Prices_from_Arabic_Online_Listings_in_Saudi_Arabia.pdf)).

Aqar's robots.txt blocks search, district and category paths, and the site returns HTTP 403 to automated clients, including its terms page ([robots.txt](https://sa.aqar.fm/robots.txt)). Bayut.sa blocks listing detail pages and `/api/` ([robots.txt](https://www.bayut.sa/robots.txt)). Paid Apify actors scrape all four major platforms at about USD 4 per 1,000 listings. They use the mandatory **REGA ad licence number** as a dedup and cross-platform join key, and Aqar rows add the REGA-declared price ([Apify](https://apify.com/constructive_calm/saudi-real-estate-scraper.md)). The actor's own page says platform terms still govern use.

Open listing dumps are small, mostly 2021–2023, and badly duplicated. One Kaggle Aqar set is 59% exact duplicates ([Kaggle](https://www.kaggle.com/datasets/lama122/saudi-arabia-real-estate-aqar)). Older dumps were 23–60% duplicates, which the licence key would solve.

For a district × type median model, listings help most as aggregates: mean street width, share of north-facing units, median building age and active supply by district. Joining listings to individual deeds is not realistic. REGA publishes only national ad-licence totals (112,728 in Q1 2026, second-hand), so supply by district has to be built from deduplicated listings ([REGA](https://rega.gov.sa/)).

The asking-to-sale gap has no rigorous measure. Blog estimates of 6–10% citywide, wider for villas, are unsourced ([sandsofwealth](https://sandsofwealth.com/blogs/news/riyadh-housing-prices)). THAMAN's Haraj listings plus its own deed medians could produce the first defensible ratio.

## Dated policy shocks outrank static district layers as drivers

THAMAN's own experiment found no gain from static megaproject, amenity and rent features. That is expected: a lagged district × type median already absorbs anything that does not change over time. The research instead points to **changes over time that hit some districts and not others**.

| Shock | Date | Districts affected | Source |
|---|---|---|---|
| North Riyadh land release (total 81.48 km²); plots offered at ≤ SAR 1,500/m², with a 10-year resale ban | ~2025-03-29 | North; release-zone districts not named | [Saudi Gazette](https://saudigazette.com.sa/article/650536) |
| White Land Tax tiers (10 / 7.5 / 5%) on vacant holdings ≥ 5,000 m² | Law gazetted 2025-05-12; Riyadh zones announced 2025-08-27 | 10% tier reportedly includes Al-Malqa, Hittin, Al-Nakhil, Al-Yasmin, Al-Sahafa, Al-Sulaimaniyah (law-firm summary) | [KPMG](https://kpmg.com/sa/en/home/insights/2025/09/tax-flash-publication-of-implementing-regulations-for-white-land-tax.html); [Mondaq](https://www.mondaq.com/saudiarabia/property-taxes/1688784/white-land-tax-in-saudi-arabia-implementing-regulations-and-riyadh-roll-out) |
| Tawazoun capped-price plots | Platform 2025-09-14; lottery of 10,024 plots in December 2025 | Al-Qirawan, Al-Malqa, Al-Nakheel, Al-Narjis, Namar, Al-Rimayah, Al-Rimal, Al-Janadriyah | [Argaam](https://www.argaam.com/en/article/articledetail/id/1866805) |
| Five-year rent freeze | 2025-09-25 | All districts inside the urban boundary | [Arab News](https://www.arabnews.com/node/2616697) |
| Registry go-live, phased by district | 2023–2025, one announcement per phase | Lists in each REGA announcement | [REGA](https://rega.gov.sa/en/media-center/news/rega-announces-launch-of-real-estate-registry-operations-for-58-districts-in-riyadh-city-and-the-governorates-of-al-diriyah-and-al-muzahimiyah) |

The registry date matters beyond pricing. It marks when a district's deeds move from MOJ to the registry, so it doubles as a flag for coverage and data source. The Tawazoun and 10% tax districts overlap (Al-Malqa, Al-Nakheel), so the two effects cannot be cleanly separated. For a valuation model that does not matter, but it does matter for any causal claim. Knight Frank reports land falls of "20 to 30 percent" in extreme Riyadh cases after the tax rise ([AGBI](https://www.agbi.com/analysis/real-estate/2026/07/saudi-land-sales-slump-after-higher-tax-kicks-in/)). This is the most likely explanation for THAMAN's higher out-of-time error on plots. It argues for interacting the regime flags with property type, plus shorter lag windows for plots.

The metro is the one driver with a measured, time-varying effect. All lines opened between 1 December 2024 and 5 January 2025 ([Arab News](https://www.arabnews.com/node/2583142)). Knight Frank compared homes within a 15-minute walk of a station with homes farther away in the same district. Al Yarmuk villas near stations rose 78% against 22% farther away, while mature Al Malqa near-station homes rose 6 points *less* than farther ones. For apartments it reports about SAR 96/m² per 500 m closer to a station ([Knight Frank](https://www.knightfrank.ae/newsroom/article/2025/10/impact-of-riyadh-metro-on-real-estate)). The method and sample sizes are not disclosed. THAMAN already has station distance. The new feature would be **distance × after opening × district maturity**, with Knight Frank's gradient as a sanity check on its size.

Static layers are worth less. Census 2022 has no public district-level table ([Argaam](https://www.argaam.com/en/article/articledetail/id/1647819)). GASTAT mentions a 2026 collection of population inside Riyadh's development boundary that was not opened ([GASTAT](https://www.stats.gov.sa/en/tags/population?page=1)). Building permits exist only as one-at-a-time Balady lookups and national half-year counts ([MoMAH](https://momah.gov.sa/en/news/ministry-municipalities-and-87)). Riyadh Municipality's open data covers parks, green space and assets, not permits ([alriyadh.gov.sa](https://www.alriyadh.gov.sa/en/data-sets)). No satellite layer was checked this session. Candidates are night lights, building footprints and built-up surface, all unconfirmed, and are best used as a population or construction proxy only if a time-varying signal is needed.

Macro and credit series vary only by time, so in THAMAN they act as quarter effects. They mainly help when extrapolating the latest lag forward one quarter. New bank mortgages to individuals fell from SAR 10.5bn (January 2025, +39% y/y) to SAR 5.55bn (October 2025, −32%) ([Argaam](https://www.argaam.com/en/article/articledetail/id/1862881)). SAMA's repo rate was cut from 5.00% to 4.25% between September and December 2025 ([SAMA](https://www.sama.gov.sa/en-US/MediaCenter/News/Pages/news-1124.aspx)). GASTAT's Riyadh-region price index slowed from +3.6% (Q2 2025) to +1.0% (Q3 2025) ([Argaam](https://www.argaam.com/en/article/articledetail/id/1851033)), then reached +4.6% in Q3 2026 (second-hand) ([GASTAT](https://stats.gov.sa/documents/20117/2435267/REPI+Q3+2026+AR.pdf/fe37b219-67d0-ad22-2b72-19fe3adb82c0?t=1792394833667)). One finding gives a concrete cross-type feature: Saudi land prices Granger-cause house prices, and a 10% rise in land prices goes with about 5% on house prices in the long run ([Al-Nassar 2025](https://mdpi.com/2075-5309/15/18/3354)). That supports using the district's lagged plot median as a predictor for villas.

## The literature has no out-of-time benchmark to beat

Saudi price-modelling papers mostly fit small listing samples on random splits. Their reported R² values of 0.65–0.91 are not comparable with THAMAN's out-of-time MedAPE.

| Study | Data | Validation | Reported accuracy |
|---|---|---|---|
| Baqasah 2026, IJACSA ([PDF](https://thesai.org/Downloads/Volume17No10/Paper_44-Predicting_Apartment_Prices_from_Arabic_Online_Listings_in_Saudi_Arabia.pdf)) | 14,934 Aqar apartments (4,007 in Riyadh), 2022 | Grouped 5-fold CV; held-out city | MAPE 9.3% on test; 7.0% random split vs **20.2% held-out city** |
| Ezzeldin & Abouagwa 2025 ([PDF](https://pdfs.semanticscholar.org/ad2a/a694b1dbf25095481b4c8cb8513d7bca1752.pdf)) | 2,997 Aqar units, 5 Riyadh districts, Q3 2024 | Random 70/30 split | RF R² 0.907; hedonic 0.803 |
| Louati et al. 2022 ([record](https://psau.sa.elsevierpure.com/en/publications/price-forecasting-for-real-estate-using-machine-learning-a-case-s)) | 5,946 north Riyadh plots, 2018–20 (DAAL, from MOJ) | Random 70/30 split | RF MAE SAR 233,182 (second-hand) |
| Alshammari 2023 (via Baqasah Table I) | 59,846 MOJ deeds, Jan–Apr 2022 | Random 70/30 split | RF R² 0.65 (second-hand; table scrambled) |
| Nawaf58, GitHub ([repo](https://github.com/Nawaf58/Saudi-Real-Estate-Price-Prediction)) | 1.24M MOJ deeds, 2020–2026 | Random 80/20 split | **Median error 25.7%**, R² 0.72 |
| HayaSaleh97, GitHub ([repo](https://github.com/HayaSaleh97/saudi-property-dashboard)) | 1.39M MOJ sales | Out-of-time: tuned on 2024, tested on 2025 | MAE 22.69% below a median baseline; no absolute figure |
| abdullrahman-ahmed, GitHub ([repo](https://github.com/abdullrahman-ahmed/riyadh-price-prediction)) | 131k Riyadh MOJ deals, 2023–25 | 80/20 split, not stated as time-based | RF R² 0.80; district 51% and area 45% of importance |
| Alali 2026, KFUPM MSc ([eprints](https://eprints.kfupm.edu.sa/id/eprint/144446/)) | Riyadh and Eastern Province | XGBoost/CatBoost vs GraphSAGE | No metrics; embargoed to May 2027 |

Three lessons carry over to THAMAN.

**Error rises sharply outside random splits.** Baqasah's jump from 7.0% to 20.2% is in line with THAMAN's own gap between OOF (8.6%) and out-of-time (16–22%) error. Spatial cross-validation research says the same: "nonspatial cross validation overestimates predictive accuracy" ([Ahmed & Hawkins 2026](https://arxiv.org/abs/2609.00375)).

**On deed data, district and area dominate.** Further gains come from attributes such as building text, which deeds lack.

**Thin type segments fail.** In a Bahrain study, villa models with n = 482 got a test R² of −0.43 ([via Baqasah](https://thesai.org/Downloads/Volume17No10/Paper_44-Predicting_Apartment_Prices_from_Arabic_Online_Listings_in_Saudi_Arabia.pdf)). That is a direct warning for THAMAN's villa and residential-building segments.

Driver studies offer data leads more than coefficients. A KSU greenspace study matched Suhail parcel plans to Aqarsas sales from 2009–2024. Its coefficients contradict its own abstract (−26% vs −2–4% for major-road parks) ([Ledraa & Aldubikhi 2025](https://mdpi.com/2075-5309/15/12/2088)). Chikhmous and Rahman found proximity to *future* metro stations raised 2019 apartment prices ([Springer](https://link.springer.com/article/10.1007/s41324-023-00565-7)).

For accuracy standards, the IAAO AVM standard sets a median ratio of 0.90–1.10. COD should be 5–15 for heterogeneous residential and 5–25 for vacant land, and PRD 0.98–1.03. The standard endorses testing on sales after calibration ([IAAO](https://www.iaao.org/wp-content/uploads/Standard_on_Automated_Valuation_Models.pdf)). The ratio-studies standard allows looser targets in "rapidly changing markets" ([IAAO 2013](https://www.audits2.ga.gov/wp-content/uploads/2024/08/Standard_on_Ratio_Studies.pdf)), which gives a citable basis for Riyadh 2025–26. Taqeem has published no AVM guidance ([IVSC](https://www.ivsc.org/wp-content/uploads/2021/09/Taqeemcasestudy.pdf)). No Saudi or Gulf AVM accuracy figures were found.

## Source register with priorities for THAMAN

Priority means expected value for a model driven by lagged district × type median SAR/m². **P1**: act now. **P2**: worth a bounded experiment. **P3**: validation or reference only. **P4**: skip.

**Verification:**
- **V**: the research notes fetched the page directly.
- **V (abs.)**: only the abstract or record page was read.
- **V (news)**: confirmed through a news report quoting the source.
- **2H**: second-hand, from a search snippet, press report or another paper's review table.

### Sale prices

| Source | Contents | Granularity | Coverage | Access / licence | Verif. | Priority and use |
|---|---|---|---|---|---|---|
| [REGA rei platform](https://rei.rega.gov.sa/en/advanced-search/deals) | Deals; average SAR/m² and counts by asset type (incl. villa, duplex, floor) | District × type × period (5 cities) | Index from Q1 2021; deals updated daily | Nafath login; no export or API; no licence stated | V | **P1**: villa anchor and second district lag; request bulk access from REGA |
| [REGA open-data sales indicators](https://rega.gov.sa/en/open-data/lates-open-data/?page=3) | Total price, average SAR/m², area, contracts, type | City and district | To Q4 2024 | Free download; format and licence not shown | V (list); 2H (contents) | P2: typed history (THAMAN uses 2024 Q2) |
| [REGA monthly bulletins via Argaam](https://www.argaam.com/ar/article/articledetail/id/1930794) | Riyadh sales value and counts by land, apartment, villa, duplex, floor | City × type × month | 2026 | Press | V (news) | P2: validate a classifier that infers villas |
| [Aleqt, REGA special statistics](https://www.aleqt.com/العقارات/أسعار-الفلل-في-الرياض-تتراجع-134-والأراضي-51-12289) | Year-on-year % by type | City | Q2 2026 vs Q2 2025 | Press | V | P3: villa drift check (−13.4%) |
| [Xmap transactions](https://www.xmap.ai/data-catalogs/saudi-arabia-real-estate-transactions) | Per-deed: date, neighbourhood, lat/lon, parcel, type (no villa), area, price, SAR/m² | Deed | 2025-09-08 to 2026-11-29; 54,005 Riyadh rows | CSV/Parquet/API from USD 1,000 per city per month; 5,000-row sample free | V | **P1**: free sample to cross-check Suhail; paid backfill if gaps appear |
| Suhail (in use) ([App Store](https://apps.apple.com/us/app/%D8%AA%D8%B7%D8%A8%D9%8A%D9%82-%D8%B3%D9%87%D9%8A%D9%84-%D8%A7%D9%84%D8%B9%D9%82%D8%A7%D8%B1%D9%8A/id1546256477)) | Processed deeds, index, AVM | Deed | 2020–2026 | App; no public API documentation | 2H | Current backbone |
| [Raghdan](https://raghdan.sa/ar/market/%D8%A7%D9%84%D8%B1%D9%8A%D8%A7%D8%B6/?page=4) | Median SAR/m²; quarterly rents | 221 districts, no type split | 2020 to 2026 Q2 | Free view; "all rights reserved" | V | P3: rough check; internally inconsistent |
| [civillizard mirror](https://raw.githubusercontent.com/civillizard/Saudi-Real-Estate-Data/main/README.md) | MOJ quarterly and monthly files, REGA sales and rent indicators | Deal; region-level for REGA | 2020 to Q1 2026 | KSA Open Data License | V | P2: history and audit; check Riyadh city coverage after 2025 Q1 |
| [MOJ totals via Al-Watan](https://www.alwatan.com.sa/article/1176707); [SREM API guide](https://prod-srem-business-api-srem.moj.gov.sa/api/v1/Download/DownloadGuide) | Regional totals; API of unknown scope | Region | 2025 | Public; API unverified | 2H | P3: check whether SREM serves deal data |
| [Knight Frank H1 2025](https://www.argaam.com/en/article/articledetail/id/1840590); [Cavendish Maxwell Q3 2025](https://www.arabnews.pk/node/2627654); [CBRE](https://www.cbre.com/insights/figures/saudi-arabia-real-estate-market-review-q3-2025) | SAR/m² for apartments and villas | City plus a few districts | 2025 | Free reports and press | V (news) | P3: point checks for villa and apartment levels |
| [Bayut Q1 2026 blog](https://www.bayut.sa/blog/en/market-intelligence/riyadh-real-estate-prices-q1-2026-trends-yields-best-districts/) | District ranges from pooled consultancy figures | District group | 2025–Q1 2026 | Free | V | P4: unattributed mixture |
| [GASTAT REPI](https://www.stats.gov.sa/documents/20117/2435267/RPI+Q1+2025+EN.pdf/6385a45f-e30d-5744-0b2d-661512e15bec) | Price index by sector and type | National and Riyadh region | Quarterly to Q3 2026 | Free PDF and Excel | V | P2 (in use): citywide drift and macro check |

### Rents and listings

| Source | Contents | Granularity | Coverage | Access / licence | Verif. | Priority and use |
|---|---|---|---|---|---|---|
| [REGA rei rental market (Ejar)](https://rei.rega.gov.sa/en/advanced-search/rental-market) | Average rent per unit and contract counts | District × unit type | Monthly, rolling 12 months | Dashboard only; no licence stated | V | P2: pre-freeze rents as a static feature; flag the break at 2025 Q4 |
| [Aqar.fm](https://sa.aqar.fm/robots.txt) | Area, rooms, age, floor, street width, facade, lat/lon, text, REGA licence and declared price | Listing | Live | Robots.txt disallows search and district paths; 403 to bots; terms unread | V | P2: district attribute aggregates through a licensed feed only |
| [Bayut.sa](https://www.bayut.sa/robots.txt) / Wasalt / PropertyFinder | Area, rooms, furnishing, lat/lon (Bayut), REGA licence | Listing | Live | Detail pages and API disallowed in robots.txt | V (Bayut robots.txt); 2H (Wasalt, PropertyFinder) | P3 |
| [Apify multi-platform actor](https://apify.com/constructive_calm/saudi-real-estate-scraper.md) | Unified schema across four platforms | Listing | Live | USD 4 per 1,000 listings; platform terms apply | V | P2: supply counts and the asking-to-sale gap, deduplicated on licence number |
| [Kaggle Aqar sets](https://www.kaggle.com/datasets/lama122/saudi-arabia-real-estate-aqar); [samaher21](https://github.com/samaher21/Riyadh-real-estate-Regression) | Old Aqar dumps, some with street width | Listing | 2021–2023 | Licence mostly unknown | 2H | P4: stale and duplicated |
| [REGA ad licences](https://my.gov.sa/ar/services/20735) | Per-ad licence; national totals | National | 2026 | Lookup only | 2H | P3: join key, not a dataset |

### District drivers

| Source | Contents | Granularity | Coverage | Access / licence | Verif. | Priority and use |
|---|---|---|---|---|---|---|
| Policy dates (land release, tax tiers, Tawazoun, rent freeze; see the shock table above for sources) | Event dates and district lists | District × date | 2025 | Public law and press | V / 2H | **P1**: regime and district-exposure flags interacted with type |
| [REGA registry announcements](https://rega.gov.sa/en/media-center/news-announcements/rega-announces-start-of-registration-in-11-districts-in-riyadh-city-beginning-22-muharram/) | Go-live date per district | District | 2023–2025 | Public | V | **P1**: flag for data source and coverage |
| [Knight Frank metro study](https://www.knightfrank.ae/newsroom/article/2025/10/impact-of-riyadh-metro-on-real-estate) | Near-station premia | 3 districts | Q2 2023 to Q2 2025 | Free (PDF too large to fetch) | V (press release) | P2: distance × after-opening × maturity |
| [Riyadh Municipality open data](https://www.alriyadh.gov.sa/en/data-sets) | Parks, green space, assets, roads | Facility | Updated 2026 | Open; formats not shown | V | P4: static; similar features gave no gain |
| [Balady permits](https://balady.gov.sa/en/services/building-permit-inquiry) / [MoMAH counts](https://momah.gov.sa/en/news/ministry-municipalities-and-87) | Permit lookup; national counts | Permit / national | H1 2026 | Lookup only | 2H | P3: district supply needs a formal request |
| [GASTAT population](https://www.stats.gov.sa/en/tags/population?page=1) | Census 2022; 2026 boundary collection | Governorate (district not found) | 2022, 2026 | Open data portal | V (tag page) | P3 |
| Satellite (VIIRS, building footprints, GHSL) | Night lights, footprints, built-up area | 10–500 m | Varies | Open (unverified) | Unverified | P3: only as a construction or population proxy |

### Macro and credit

| Source | Contents | Granularity | Coverage | Access / licence | Verif. | Priority and use |
|---|---|---|---|---|---|---|
| [SAMA monthly bulletin](https://www.sama.gov.sa/en-US/EconomicReports/MonthlyStatistics/Monthly_Bulletin_Aug_2025.pdf) | New residential mortgages (value, count) | National × month | 2024–2026 | Free PDF and XLS | V (figures via Argaam) | P2: quarter-level nowcast of drift |
| [SAMA policy rate](https://www.sama.gov.sa/en-US/MediaCenter/News/Pages/news-1124.aspx); [SAIBOR](https://www.focus-economics.com/country-indicator/saudi-arabia/interest-rate-1) | Repo 5.00% → 4.25% (Sep–Dec 2025); 3-month SAIBOR | National | 2023–2025 | Free | V / 2H | P3 |

### Literature and standards

| Source | Contents | Granularity | Coverage | Access / licence | Verif. | Priority and use |
|---|---|---|---|---|---|---|
| [Baqasah 2026](https://thesai.org/Downloads/Volume17No10/Paper_44-Predicting_Apartment_Prices_from_Arabic_Online_Listings_in_Saudi_Arabia.pdf) | Benchmark, text features, review table | Listing | 2022 | Open access | V | P2: benchmark and text-feature method |
| [Al-Nassar 2025](https://mdpi.com/2075-5309/15/18/3354) | Land → housing VECM | National | 2014–2025 Q1 | Open access | V | P2: supports plot lag as a villa feature |
| [Ledraa & Aldubikhi 2025](https://mdpi.com/2075-5309/15/12/2088) | Greenspace hedonic; Suhail plans and Aqarsas sales | Parcel | 2009–2024 | Open access | V | P3: Aqarsas is a data lead |
| [IAAO AVM standard](https://www.iaao.org/wp-content/uploads/Standard_on_Automated_Valuation_Models.pdf) | Ratio, COD, PRD and PRB targets | Not applicable | 2018 | Free | V | **P1**: report per type against Table 2 |

## Conclusion

THAMAN's next accuracy gain is more likely to come from fixing what the main input means than from adding more inputs. The deed feed lost the villa label and part of Riyadh city's coverage when the Real Estate Registry took over. REGA's district × type averages (with villa) and Xmap's deed sample are the two ways to measure that damage and repair it. Both are cheap compared with a retrain. The 2025 policy shocks map district by district and are tied to plots, so they are the best explanation for the weakness in the plot segment. They should enter as type-interacted regime flags, not as static spatial layers.

The literature has no out-of-time Saudi benchmark at all. So THAMAN would be the first to report one, along with IAAO ratio, COD and PRD by type. Measured against the IAAO standard, the 16–22% figure is closer to the frontier than R² comparisons with random-split listing papers would suggest.

Three questions stay open and decide the next steps:

- Can REGA grant bulk access to rei?
- Does the SREM API serve deal-level data?
- Can listing aggregates be licensed rather than scraped?
