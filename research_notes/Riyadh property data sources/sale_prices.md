# Riyadh residential sale-price data sources, 2025–2026 (incl. villas)

Research date: 2026-12-12. "Verified" means the page was fetched directly. "Second-hand" means it comes from a search snippet or a news report. No personal or owner data was collected.

## 1. REGA Real Estate Indicators (rei.rega.gov.sa) and REGA open data: district × type × quarter for Riyadh 2025–2026?

### Takeaway
REGA's rei.rega.gov.sa platform is the only official source that computes the right statistic: average price per m² by district × asset type × period, in the 5 major cities including Riyadh. There are two catches. Viewing deal-level data needs a Nafath login, and there is no documented API or bulk export. REGA's downloadable "Sales Indicators – Riyadh Province" open-data files (city + district) appear to stop at **Q4 2024**, so no bulk 2025–2026 district file was found.

### Cited Findings
- The rei.rega.gov.sa deals page "displays all real estate transactions registered across various regions of the Kingdom", is "updated daily on business days", covers all unit types, and needs National Unified Access (Nafath) login to view the full data. No export or API is visible. Page modified 2026/11/11. (verified) — [REGA deals](https://rei.rega.gov.sa/en/advanced-search/deals)
- District-level search is available in the five major cities: Riyadh, Jeddah, Dammam, Makkah, Madinah. (second-hand snippet) — [REGA FAQ](https://rei.rega.gov.sa/en/frequently-questions/); [advanced search](https://rei.rega.gov.sa/en/advanced-search)
- Methodology: "for each district and each asset type, the average price per square meter is calculated and the total number of transactions… recorded for each time period". Districts need enough periods of transactions. Areas with fewer than 6 transactions are excluded (the <6 rule is from a snippet). The published index is Laspeyres, base year 2023, starting Q1 2021, quarterly. The "Residential" asset type includes apartments, villas, duplexes, floors and residential land. Outliers are excluded, but the method is not described. The page names no data source (MOJ or Registry). (verified) — [REGA standard indicator methodology](https://rei.rega.gov.sa/en/methodologies/standard-indicator)
- The platform warns that it shows *average* prices of transactions in the chosen area and period, not the price of a specific property. (second-hand) — [REGA FAQ](https://rei.rega.gov.sa/en/frequently-questions/)
- REGA open-data list, page 3: "Sales Indicators, Riyadh Province – Q4 2024" and "– Q3 2024" are the most recent Riyadh sales-indicator entries seen. Quarterly. Format and licence are not shown on the listing page. (verified) — [REGA latest open data p.3](https://rega.gov.sa/en/open-data/lates-open-data/?page=3)
- The Riyadh Province sales-indicator files contain total price, average price per m², area, number of contracts and property type, by city and district. Q1/Q2 2024 editions are also listed. (second-hand snippet) — [REGA open data p.4](https://rega.gov.sa/en/open-data/lates-open-data/?page=4); [p.5](https://rega.gov.sa/en/open-data/lates-open-data/?page=5)
- REGA open-data page 1 (modified 2026/06/23) lists only rental indicators (2019–2024) and an owners-by-gender 2024 file. No 2025 sales file is listed. (verified) — [REGA latest open data](https://rega.gov.sa/en/open-data/lates-open-data/)
- REGA also produces monthly market bulletins, reported by Argaam. Residential sales are split into **land / apartment / villa / duplex / floor / other**, with Riyadh broken out: July 2026 Riyadh sales were SAR 15.68bn and 7,670 deals. These bulletins give counts and values only, no per-m². (verified via news) — [Argaam July 2026](https://www.argaam.com/ar/article/articledetail/id/1930794); [Argaam Sep 2026](https://www.argaam.com/ar/article/articledetail/id/1945189); [Argaam Oct 2026](https://www.argaam.com/ar/article/articledetail/id/1955492)
- REGA "special statistics" given to Al-Eqtisadiah for Riyadh, Q2 2026 vs Q2 2025: villas −13.4%, land −5.1%, apartments +0.6%, residential overall −5.1%. Percentages only, no district breakdown, not publicly released. (verified) — [Aleqt, 20 Jul 2026](https://www.aleqt.com/العقارات/أسعار-الفلل-في-الرياض-تتراجع-134-والأراضي-51-12289)
- REGA quarterly "Real estate sector performance" PDF for Q3 2025 exists (not opened). — [REGA PDF](https://rega.gov.sa/media/earpbs4g/%D8%A3%D8%AF%D8%A7%D8%A1-%D8%A7%D9%84%D9%82%D8%B7%D8%A7%D8%B9-%D8%A7%D9%84%D8%B9%D9%82%D8%A7%D8%B1%D9%8A-%D8%A7%D9%84%D8%AB%D8%A7%D9%84%D8%AB-2025.pdf)
- GASTAT Real Estate Price Index Q3 2026 (city/region level only): national +1.2% YoY, Riyadh region +4.6%. (second-hand) — [GASTAT REPI Q3 2026 AR](https://stats.gov.sa/documents/20117/2435267/REPI+Q3+2026+AR.pdf/fe37b219-67d0-ad22-2b72-19fe3adb82c0?t=1792394833667)

### Inferences
- rei.rega.gov.sa is the best official match for the model's target statistic: district × asset-type average SAR/m² per quarter, Riyadh, 2025–2026. Because it needs a login, getting data out would mean manual export or a formal data request to REGA. Undocumented scraping behind Nafath is not advisable.
- REGA internally classifies residential sales as land / apartment / villa / duplex / floor. So villa-labelled aggregates exist officially even where deal feeds such as Suhail label them "مبنى سكني".
- The platform reports means, not medians. They would need calibration against Suhail medians.

### Gaps
- Could not confirm whether any 2025 or 2026 Riyadh district sales-indicator files exist on pages 2 and 4 of the REGA list or on open.data.gov.sa. Pages 3–5 showed only 2024.
- File format and licence of the REGA open-data files were not visible. open.data.gov.sa usually applies the KSA Open Data License; the civillizard repo states this for its REGA copies (see Q5).
- No public API was found for rei.rega.gov.sa.

## 2. Real Estate Registry (rer.sa), Saudi Real Estate Exchange (srem.moj.gov.sa), MOJ open data after Q1 2025

### Takeaway
No public post-2025 Riyadh deal file was found from the Registry or MOJ. MOJ still publishes national and regional totals for 2025: about 200k deals, with Riyadh region about 52.6k deals and about SAR 87.7bn. The Registry's in-kind registration (التسجيل العيني) kept expanding across Riyadh districts through late 2025. That is consistent with Riyadh city deeds leaving the MOJ deal files.

### Cited Findings
- MOJ interactive reports for 2025: about 200,275 deals nationally (the same article also says 200,851), with Riyadh region first at about 52,611 deals and about SAR 87.7bn. (second-hand) — [Al-Watan](https://www.alwatan.com.sa/article/1176707)
- Real Estate Exchange: Riyadh deal value was SAR 28.1bn in Q1 2025 (−1%). (second-hand) — [Aleqt Apr 2025](https://www.aleqt.com/2025/04/05/article_2759393.html)
- MOJ "live display of real estate deals" (العرض الحي للصفقات العقارية) e-service page exists. Not opened. — [MOJ e-service](https://www.moj.gov.sa/ar/eservices/pages/acf3f663-48da-4867-b052-542308660e63.aspx)
- SREM has a public API host with a guide download endpoint. Not opened. Its purpose and whether it serves deal data are unverified. — [SREM DownloadGuide](https://prod-srem-business-api-srem.moj.gov.sa/api/v1/Download/DownloadGuide); MOJ platform guide PDF: [Guidelines](https://www.moj.gov.sa/Documents/Sharing/GuidelinesForRealEstateStockExchangePlatform.pdf)
- MOJ launched "real estate data" (البيانات العقارية) through the Exchange. (second-hand headline) — [Asharq Al-Awsat](https://aawsat.com/node/4916501)
- REGA started Registry work in 166 Riyadh districts, then a further 18 districts (5,637 parcels) from 23 Nov 2025, and 59k parcels in Riyadh + Jeddah (Sep 2025). (second-hand) — [Sabq](https://sabq.org/article/slmTo_-); [Al Arabiya Nov 2025](https://www.alarabiya.net/aswaq/realestate/2025/11/12/العقار-السعودية-تعلن-بدء-اعمال-السجل-العقاري-لـ-18-حيا-بمنطقة-الرياض); [Al Arabiya Sep 2025](https://www.alarabiya.net/aswaq/realestate/2025/09/14/السجل-العقاري-يبدا-تسجيل-اكثر-من-59-الف-قطعة-عقارية-في-الرياض-وجدة)

### Inferences
- Registry-era Riyadh deals seem to reach the public only through REGA's indicators platform and REGA bulletins, and through resellers such as Suhail and Xmap (see Q3). No open per-deal file from rer.sa was found.

### Gaps
- rer.sa itself was not fetched. No evidence of a public deals dataset or API there.
- The SREM API guide was not opened, so its scope is unknown.

## 3. Commercial platforms exposing actual transaction prices (Suhail, Xmap, Raghdan, Bayut, Wasalt, Aqar)

### Takeaway
Deal-level registry data for Riyadh in 2025–2026 is sold commercially. **Xmap** offers registry deeds from 2025-09-08 to 2026-11-29 with neighbourhood, type and SAR/m², as CSV/Parquet/API, from USD 1,000 per city per month. **Raghdan** publishes free district medians (sale) through 2026 Q2, but with no type split and with internally inconsistent numbers. No public Suhail API documentation was found. Bayut's figures are consultancy aggregates or asking prices, not deals. No TruValue, Wasalt or Aqar transaction feeds were found.

### Cited Findings
- **Xmap** "Real Estate Transactions Data – Saudi Arabia" (verified):
  - Source: "compiled from Saudi public property-registry records".
  - Granularity: one row per property sold, with date, city, neighbourhood, lat/lon, block/parcel, property type, land use, plot area, area conveyed, price, and price per m².
  - Type categories: Land plot, Vacant land, **Residential building**, Apartment, Empty land, Other. No "villa" category.
  - Window and volume: 2025-09-08 → 2026-11-29; 54,005 Riyadh transactions in that window.
  - Access: CSV/Parquet, API under licence, from USD 1,000 per city per month, free 5,000-row sample.
  - — [Xmap catalog](https://www.xmap.ai/data-catalogs/saudi-arabia-real-estate-transactions)
- **Raghdan** Riyadh market page (verified):
  - Coverage: median SAR/m² for 221 districts, citywide median 3,281 SAR/m², 334,493 transactions, 2020 – 2026 Q2.
  - Missing: no property-type split and no methodology. Footer says "all rights reserved".
  - Inconsistencies: the same district shows different values on the same page (Al-Ulaya 10,470 vs 11,731; Al-Hair 683 vs 857).
  - — [Raghdan Riyadh](https://raghdan.sa/ar/market/%D8%A7%D9%84%D8%B1%D9%8A%D8%A7%D8%B6/?page=4)
- **Suhail** (verified only via search results; no API documentation found):
  - What it is: a Saudi real-estate data firm founded in 2020 with an app, map-based processed deals, its own index, AVM, and built/unbuilt status "based on official data sources".
  - — [App Store](https://apps.apple.com/us/app/%D8%AA%D8%B7%D8%A8%D9%8A%D9%82-%D8%B3%D9%87%D9%8A%D9%84-%D8%A7%D9%84%D8%B9%D9%82%D8%A7%D8%B1%D9%8A/id1546256477); [Eye of Riyadh](https://www.eyeofriyadh.com/directory/details/13817_suhail)
- **Bayut Q1 2026 Riyadh article** (verified):
  - District ranges with no property type: Al Malqa/Hittin/Nakheel 9,000–16,000; KAFD/Olaya 6,600–10,500; Narjis/Arid 6,200–8,500; Rimal 5,000–7,500; South Riyadh 3,200–5,500 SAR/m².
  - City averages, 2025: apartments 6,245, villas 5,640 SAR/m².
  - Sources are pooled (JLL Q3 2025, Cavendish Maxwell H1 2025, Knight Frank, etc.) and not mapped to individual figures.
  - — [Bayut blog](https://www.bayut.sa/blog/en/market-intelligence/riyadh-real-estate-prices-q1-2026-trends-yields-best-districts/)
- Bayut KSA Market Digest gives weekly asking-price medians and cites REGA for "registered prices". (second-hand snippet) — [Bayut Market Digest](https://www.bayut.sa/en/market-intelligence/)

### Inferences
- Xmap's type list (Residential building / Apartment / land, with no villa) mirrors Suhail's labelling. That suggests the registry-era public deal feed itself lacks a villa label, and that Suhail and Xmap share an upstream source.
- Xmap could serve as a cross-check or backfill for Suhail from Sep 2025. Its sample is free.

### Gaps
- No Wasalt, Aqar, or Bayut TruValue transaction-price product for KSA was found.
- Terms of use for Suhail, Xmap or Raghdan were not read.
- Xmap does not say what happens before 2025-09-08 (gap from 2025 Q2 to Q3).

## 4. Separating villa sales in 2025–2026: how sources classify villa vs residential building vs floor/duplex

### Takeaway
Official REGA aggregates use villa / duplex / floor / apartment / land, and the rei indicator asset types include villas. Registry-sourced deal feeds that reach third parties (Xmap, and per the project Suhail) use "Residential building / Apartment / land plot", with no villa. Villa-specific prices for 2025–2026 are therefore available officially only as REGA aggregates (rei platform, bulletins), as consultancy city- or district-level figures, or by inference. A heuristic would be: a "مبنى سكني" on a plot of roughly 200–900 m², single unit, in a villa-zoned district.

### Cited Findings
- REGA's monthly breakdown of residential sales: land, apartment, villa, duplex, floor, other. Villa and floor deal counts rose 24% and 41% YoY in July 2026, and villas rose 12% YoY in September 2026. (verified via Argaam) — [Argaam Jul 2026](https://www.argaam.com/ar/article/articledetail/id/1930794); [Argaam Sep 2026 (second-hand)](https://www.argaam.com/ar/article/articledetail/id/1945189)
- The rei "Residential" asset type includes apartments, villas, duplexes, floors and residential land. (verified) — [REGA methodology](https://rei.rega.gov.sa/en/methodologies/standard-indicator)
- Xmap registry deeds: types are "Residential building", "Apartment", and several land types. No villa. (verified) — [Xmap](https://www.xmap.ai/data-catalogs/saudi-arabia-real-estate-transactions)
- civillizard notes that MOJ's `تصنیف العقار` column gives only the sector. Land-vs-built property type exists only in 2023 Q1–Q3 MOJ sales and in REGA indicator files. (verified) — [civillizard README](https://raw.githubusercontent.com/civillizard/Saudi-Real-Estate-Data/main/README.md)
- Villa price signals for Riyadh:
  - Q2 2026: villas −13.4% YoY (REGA via Aleqt). — [Aleqt](https://www.aleqt.com/العقارات/أسعار-الفلل-في-الرياض-تتراجع-134-والأراضي-51-12289)
  - Q3 2025: Riyadh villas SAR 5,500/m², +10.1% YoY (Cavendish Maxwell). — [Arab News](https://www.arabnews.pk/node/2627654)
  - Q2 2025: villas SAR 5,470/m², +8% (Knight Frank). — [Argaam](https://www.argaam.com/en/article/articledetail/id/1840590)
  - June 2025: villas 5,396/m². — [Zawya](https://www.zawya.com/en/business/real-estate/riyadh-residential-sales-values-surge-63-to-175bln-mujmlhum)
  - GASTAT Q3 2026: "villas −7.7%" nationally (headline). — [Sabq](https://sabq.org/article/5xovp0k)

### Inferences
- Practical options are:
  - (a) Get REGA rei villa district averages (manual or by request) and use them as a villa anchor or calibration.
  - (b) Classify Suhail "مبنى سكني" deals with plot-size and price-band rules, then validate the classified series against REGA's monthly villa counts and values for Riyadh.

### Gaps
- No official definition separating "مبنى سكني" from "فيلا" in registry deeds was found.
- REGA bulletins' Riyadh villa breakdown (as opposed to national) was not confirmed.

## 5. Third-party mirrors (GitHub, Kaggle, Hugging Face, Apify)

### Takeaway
civillizard/Saudi-Real-Estate-Data is the main open mirror. It contains MOJ quarterly sales (stated to run to Q1 2026), MOJ monthly aggregates for 2023–2026, and REGA sales and rental indicators, all under the KSA Open Data License. Its REGA sales data is described as region-level, and the README says district-level trends are "not yet available". It does not flag the Riyadh-city gap, so the MOJ 2025 Q2+ files should be checked for Riyadh city before use. No relevant Kaggle, Hugging Face or Apify dataset for Riyadh 2025–2026 was found.

### Cited Findings
- civillizard repo (verified):
  - Volume: about 9.5M records in 360 CSVs from MOJ, REGA, KAPSARC and SAMA.
  - MOJ files: `moj/sales/` (24 quarterly files), `moj/monthly/` (52 files, 2023–2026), `moj/real-estate/` (190 files, 2024–25).
  - REGA files: `rega/` Sales-transaction-* and Rental-indicators-*.
  - Dates: data updated 2026-04-11; MOJ sales coverage 2020 – Q1 2026.
  - Licence: data under KSA Open Data License (redistribution with attribution); code under MIT.
  - REGA sales covers 6 of 13 regions, Riyadh included.
  - — [README](https://raw.githubusercontent.com/civillizard/Saudi-Real-Estate-Data/main/README.md); [listing](https://project-awesome.org/r/civillizard-Saudi-Real-Estate-Data)
- An older Aqar listings EDA (asking prices, by Riyadh district) exists on GitHub Pages. It is not transactions and is undated. — [Aqar EDA](https://turkinass.github.io/Aqar_Real_Estate_EDA/aqar_report.html)

### Inferences
- civillizard is useful for the pre-2025 Q2 history and for REGA region-level aggregates. It cannot replace Suhail for Riyadh city after 2025 Q1.

### Gaps
- Kaggle, Hugging Face and Apify were not searched in depth. No search hit surfaced any relevant 2025–2026 Riyadh transaction dataset there.

## 6. Consultancy reports with Riyadh district SAR/m² by type, 2025–2026

### Takeaway
Knight Frank gives the most district-level detail: named Riyadh districts with SAR/m² and YoY, split by apartment and villa. Cavendish Maxwell and CBRE give city-level apartment and villa SAR/m² quarterly. All of these are built on REGA/MOJ deal data, but only for a few districts. They are useful as validation points, not as model inputs.

### Cited Findings
- **Knight Frank, H1/Q2 2025**:
  - City level: Riyadh apartments SAR 6,175/m² (+10.6–11% YoY); villas SAR 5,470/m² (+8%).
  - North Riyadh villas average 8,660/m². Al-Sahafa villas 8,050 (+24%). Al-Narjis 8,750 (+17%).
  - Apartments: Al-Taawun 9,470 (+32%); King Abdullah district 7,656 (+17%).
  - — [Argaam](https://www.argaam.com/en/article/articledetail/id/1840590); [Zawya](https://www.zawya.com/en/press-release/research-and-studies/knight-frank-total-transaction-values-leap-by-49-in-madinah-as-residential-prices-rise-across-saudi-arabia-pt16b9e9)
- **Knight Frank, Oct 2025 (metro study)**: villas near metro stations rose up to 78% since 2023 (Al Yarmuk), versus 22% in peripheral areas. City villas +44%. — [Enterprise AM](https://enterpriseam.com/ksa/2025/10/26/riyadhs-metro-premium-lifts-residential-prices-by-up-to-78-knight-frank/); [Arab News](https://www.arabnews.pk/node/2619784)
- **Knight Frank, Q1 2025 dashboard** and **Summer 2025 review** (PDFs, not opened). — [Q1 2025 dashboard](https://content.knightfrank.com/research/2926/documents/en/saudi-arabia-residential-market-dashboard-q1-2025-12141.pdf); [Summer 2025](https://www.knightfrank.ae/site-assets/research/gated-reports/2025/saudi-arabia-residential-market-review-summer-2025.pdf)
- **Cavendish Maxwell, Q3 2025**: Riyadh apartments SAR 6,160/m² (+7.5%), villas 5,500 (+10.1%), about 13,000 residential sales (+19% QoQ). The PDF returned 403 when fetched. — [Arab News](https://www.arabnews.pk/node/2627654); [Arabian Business](https://www.arabianbusiness.com/industries/real-estate/saudi-property-market-shifts-as-riyadh-hits-4-7bn-jeddah-stabilises-and-dammam-surges); [CM PDF](https://cavendishmaxwell.com/resources/uploads/2025/12/Saudi-Arabia-Residential-Market-Performance-Q3-2025.pdf)
- **CBRE**: Q3 2025 market review (not opened). The 2024 report named Hittin and Al-Malqa as the top villa districts at SAR 9,500–13,500/m². — [CBRE Q3 2025](https://www.cbre.com/insights/figures/saudi-arabia-real-estate-market-review-q3-2025); [CBRE 2024 resi](https://www.cbre.com/insights/figures/saudi-arabia-residential-market-report-2024)
- **JLL, Savills, Colliers, ValuStrat**: no Riyadh district × type SAR/m² tables for 2025–2026 were found in these searches.

### Inferences
- Knight Frank district points (Sahafa, Narjis, Taawun, King Abdullah, Yarmuk) can sanity-check model villa and apartment medians for 2025.

### Gaps
- No consultancy report for 2026 with a district × type table was found.
- JLL, Savills, Colliers and ValuStrat were not covered.
