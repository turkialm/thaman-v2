# Riyadh rent data and property listing platforms (structural attributes)

Research date: 2026-12-12. "Verified" = page fetched directly in this session. "Reported" = seen only in a search-result summary or a second-hand source. No personal, phone or owner fields are recorded here.

## Ejar / REGA rental indicators (district rents by unit type, coverage, access, licence, rent freeze)

### Takeaway
The official district × unit-type rent source is the REGA Real Estate Indicators (REI) platform, built on Ejar contracts. It shows average rent per unit and contract counts at district level, updated monthly, but only as an interactive dashboard. No bulk CSV or public API was found, and no Ejar contract-level open dataset was found. Since 2025-09-25, Riyadh rents inside the urban boundary have been frozen for 5 years. Post-freeze Ejar rents therefore reflect regulation more than market clearing. That weakens price-to-rent ratios built on 2025-Q4 and later data.

### Cited Findings
- REI "Rental Market" indicators (verified): "Average Rental Value per Unit" and "Number of Rental Transactions", each by region, city, district, unit type and time period, updated monthly, source Ejar Network. Other series: a Residential Rental Price Index (Kingdom level, monthly, from GASTAT) and a Commercial Rental Price Index (quarterly, Ejar) — [REI landing page](https://rei.rega.gov.sa/en)
- REI rental services (verified): "Smart Search" suggests neighbourhoods for a unit type and price range, based on the average of the last 12 months. "Neighborhood Comparison" compares average rents between neighbourhoods over the last 12 months. "Detailed Indicator" shows the price range, average values and transaction counts per unit type within each neighbourhood. The page mentions no download or API — [REI rental market](https://rei.rega.gov.sa/en/advanced-search/rental-market)
- The REI FAQ lists its data sources as MOJ, the Real Estate Registry, the Ejar Network and SAMA, with updates monthly or quarterly depending on the indicator (reported via search summary) — [REI FAQ](https://rei.rega.gov.sa/en/frequently-questions)
- REI links out to an "Open Data" section on rega.gov.sa. The landing page does not describe the formats offered (verified) — [REI landing page](https://rei.rega.gov.sa/en)
- REI disclaimer: REGA takes no responsibility for decisions based on the displayed data. No explicit open licence was found on the pages fetched (reported via search summary) — [REI](https://rei.rega.gov.sa/en)
- Ejar volume: more than 10 million rental contracts since launch, with a daily average of 19,000 contracts. An earlier release said 8 million. These are aggregate press figures with no data download — [REGA news, 10M](https://rega.gov.sa/en/media-center/news-announcements/ejar-registers-over-10-million-rental-contracts-since-launch/); [REGA news, 8M](https://rega.gov.sa/en/media-center/news-announcements/documentation-of-8-million-contracts-on-the-ejar-platform/)
- No Ejar or REGA rental-contract dataset was found on open.data.gov.sa. A non-official site claims the Ejar API is available only to authorised parties. That site's numbers conflict with REGA's own, so it is unreliable — [search summary; tokenization site](https://sauditokenizedrealestate.pages.dev/regulatory-framework/ejar-rental-platform-tokenization/)
- Third-party extracts:
  - The GitHub repo "Moshbbab/Saudi-Real-Estate-Data" is described as 4.93M MOJ and REGA transactions (2018–2025), including rentals, across 13 regions. Its REGA rental indicators are reportedly updated "irregularly, typically annually", which conflicts with REI's own "monthly". Its coverage is stated variously as 2019–2026 or 2019–2024 (reported).
  - The repo URL returned HTTP 404 when fetched on 2026-12-12, so it may have moved or been deleted ([GitHub](https://github.com/Moshbbab/Saudi-Real-Estate-Data); [mirror listing](https://project-awesome.org/r/civillizard-Saudi-Real-Estate-Data)).
- A search summary described an "omran-intelligence/riyadh-rents-by-district" repo with quarterly average annual rents by Riyadh district and property type from REGA/Ejar. The organisation page lists no such repo (verified: only a law Q&A set, a glossary, company-name matching and a Hijri date table) — [omran-intelligence GitHub](https://github.com/omran-intelligence)
- Saddlepoint.sa publishes district yield estimates derived from Ejar rents. These are its own estimates, not official (reported) — [saddlepoint.sa/market](https://saddlepoint.sa/market)
- Raghdan.sa offers neighbourhood rent averages updated quarterly, but does not name its rental data source. Its sale price per m² comes from more than 2M MOJ deeds (2020 onward, quarterly, median-based according to a teaser) (verified page; vendor blog) — [Raghdan guide](https://raghdan.sa/en/news/what-is-the-price-and-rent-per-square-meter-in-your-neighborhood-your/)
- Rent freeze terms:
  - In force from 25 Sep 2025 for 5 years (to 2030), for residential and commercial property inside Riyadh's urban boundary, covering both existing and new contracts — [Saudi Gazette](https://saudigazette.com.sa/article/655270); [Arab News](https://www.arabnews.com/node/2616697)
  - Vacant units previously leased are fixed at the value of the last registered Ejar contract. Units never leased are set by agreement — [Argaam](https://www.argaam.com/en/article/articledetail/id/1853870)
  - Escalation clauses in leases signed on or after 25 Sep 2025 cannot apply during the freeze. Landlords have a limited objection mechanism — [Eversheds Sutherland](https://www.eversheds-sutherland.com/en/czech-republic/insights/the-big-freeze-saudi-arabia-introduces-rent-freeze-and-automatic-renewal)
  - Contracts must be registered in Ejar. Fines go up to 12 months' rent — [Gulf News](https://gulfnews.com/world/gulf/saudi/saudi-arabia-announces-rent-freeze-in-riyadh-for-five-years-1.500283302); [Arab News](https://www.arabnews.com/node/2616697)
  - REGA may extend the framework to other cities with CEDA approval — [King & Spalding](https://www.kslaw.com/insights/articles/saudi-arabia-introduces-rent-controls-and-automatic-lease-renewal)

### Inferences
- To build district price-to-rent ratios, one would capture REI district × unit-type average rents, ideally snapshots dated before 2025-09-25, and pair them with the model's district × type median sale price per m². Rents are per unit, not per m², so a unit-size assumption or listing-derived area is needed to convert them.
- After the freeze, Ejar averages for Riyadh will be sticky and anchored to the last contract. The sale-to-rent ratio becomes a policy-distorted signal. Flag a structural break at 2025-Q4.
- Because the REI page uses a rolling 12-month window, historical quarterly series probably need repeated snapshots or the third-party extracts. This is unverified.

### Gaps
- No bulk export, API or explicit licence was confirmed for the REI rental dashboards. The rega.gov.sa Open Data contents were not fetched.
- It is unclear whether REI rents are monthly or annual values, and whether they are means or medians, at district level.
- The historical depth of the district rent series on REI was not confirmed.
- The Moshbbab dataset (404) and the omran rents repo (not found) could not be verified.

## Listing platforms: fields, volume, APIs, robots/terms, open datasets

### Takeaway
Aqar.fm is the richest source of structural attributes. It is the only platform with street width and facing direction, in both filters and fields, and it exposes coordinates, district, area, rooms, age and floor. Its robots.txt disallows search, district and category paths, and it returns HTTP 403 to cloud and automated requests, including its terms page. Bayut.sa, Wasalt and PropertyFinder.sa expose coordinates (Bayut), district, area, rooms, furnishing and the REGA ad licence number, but not street width or facade. None of the platforms offers a public listings API. The existing open datasets are small, old (2021–2023) and heavily duplicated.

### Cited Findings
- Aqar.fm field set. A 2026 IJACSA paper used 19,971 Aqar.fm for-sale apartment listings scraped in Oct–Nov 2022 (verified PDF). Its fields:
  - location: city, district, `front` (facing direction: N/NE/E/SE/S/SW/W/NW, plus 3S/4S for three or four street frontages), `street_width`
  - structural: area, rooms, living rooms, bathrooms, `level` (floor), age, kitchen, garage, elevator, dimensions
  - Arabic description text
  - Missing values are coded: 0 for level and street width, −1 for age. Kitchen, garage and elevator are present in 87.8%, 62.2% and 81.6% of listings.
  - [Baqasah 2026, IJACSA 17(10)](https://thesai.org/Downloads/Volume17No10/Paper_44-Predicting_Apartment_Prices_from_Arabic_Online_Listings_in_Saudi_Arabia.pdf)
- Results from the same paper:
  - Cleaning removed 25.2% of records. 4,669 repeated ads (23.4%) shared an ad number, and 315 more were near-duplicates under different ad numbers.
  - The 14,934 retained listings include 4,007 in Riyadh (median asking price 800,000 SAR, 167 m², 4,737 SAR/m²).
  - LightGBM reached a test MAPE of 9.3% (MAE 69,985 SAR). Location features cut MAE from 134,218 to 73,645 SAR, and Arabic building text cut it a further 4.9%.
  - Data is available on request only.
  - [same paper](https://thesai.org/Downloads/Volume17No10/Paper_44-Predicting_Apartment_Prices_from_Arabic_Online_Listings_in_Saudi_Arabia.pdf)
- The paper cites prior Riyadh work: 2,997 units in five Riyadh districts (Q3 2024, 12 features); 592 Riyadh apartments from three websites (March 2024); 5,946 land parcels in north Riyadh; and 59,846 MOJ transaction records. One Riyadh study could not use district location because the source listings (Bayut and others) lacked it — [same paper, lit review](https://thesai.org/Downloads/Volume17No10/Paper_44-Predicting_Apartment_Prices_from_Arabic_Online_Listings_in_Saudi_Arabia.pdf)
- Aqar.fm robots.txt (verified):
  - `User-agent: *` disallows `/search/`, `/regions/`, `/map/`, `/map-ad/`, `/district/`, `/direction/`, `/city/`, the Arabic category paths (land, apartments, villas, buildings, and others), `/listings/*/statistics/`, GraphQL endpoints, login and bookings.
  - It lists three sitemaps.
  - [sa.aqar.fm/robots.txt](https://sa.aqar.fm/robots.txt)
- Aqar.fm returned HTTP 403 to an automated fetch of its terms page, so the ToS text is not verified — [sa.aqar.fm/terms](https://sa.aqar.fm/terms)
- Aqar.fm exposes street width as a filter on public SEO pages, for example "Shops for Sale Riyadh Street width More than 10m" and "Buildings for Sale Umm Salim … More than 15m" (reported via search) — [example](https://sa.aqar.fm/en/store-for-sale/riyadh/more-than-10m-street-width)
- Bayut.sa robots.txt (verified):
  - `User-agent: *` disallows `/property/*` and `/property/details*` (the listing detail pages), `/search/`, `/api/`, `/ajax/`, `/to-rent-ajax/`, `/for-sale-ajax/`, `/trends/`, `/stats/`, and region paths including `/riyadh-region/*` and `/ksa/*`.
  - No AI-specific bots are named, and no crawl-delay applies to `*`.
  - [bayut.sa/robots.txt](https://www.bayut.sa/robots.txt)
- Multi-platform Apify actor `constructive_calm/saudi-real-estate-scraper` (verified page, $4 per 1K listings, 75 users):
  - Fields: coordinates (Bayut and Aqar), district in AR/EN, area and plot area, bedrooms, bathrooms, living rooms, furnished (Wasalt and Bayut), price, rent period, annual rent, price per m², and `rega_license_number` (all four platforms).
  - Aqar alone adds `rega_declared_price_sar`, licence expiry and street width/direction.
  - There is no facade or floor field in the unified schema.
  - The actor uses the REGA ad licence number as a cross-platform join key.
  - Blocking: Aqar refuses cloud IPs with 403; PropertyFinder rate-limits page 2 and later from non-US IPs; Bayut blocks permit lookups from server IPs (about 40–60 rows/min via residential proxy).
  - The actor's own page says the platforms' ToS govern use.
  - [Apify actor](https://apify.com/constructive_calm/saudi-real-estate-scraper.md)
- Other Apify actors (reported; pricing from listing pages):
  - Aqar: `sian.agency/aqar-property-scraper` (from $2/1K), `s3nafps/aqar-scraper` ($1.50/1K, AR/EN), `vladignatyev/aqar-sa-scraper` ($1.20/1K), `stealth_mode/aqar-property-search-scraper`.
  - Bayut.sa: `solidcode/bayut-sa-scraper` (claims about 129,000 live Saudi listings with GPS), `rigelbytes/bayut-sa-scraper`, `fatihtahta/bayut-saudi-arabia-property-scraper` (under maintenance), and the multi-country `blackfalcondata/bayut-scraper` and `lentic_clockss/bayut-uae-scraper`.
  - PropertyFinder: the multi-country `crawlerbros/propertyfinder-scraper`.
  - Also an Aqarmap KSA actor.
  - [Apify search results](https://apify.com/sian.agency/aqar-property-scraper); [solidcode Bayut](https://apify.com/solidcode/bayut-sa-scraper)
- Open datasets (all reported via search, not downloaded):
  - Kaggle `lama122/saudi-arabia-real-estate-aqar`: Aqar rental houses in Riyadh, Jeddah, Dammam and Khobar, 3,718 posts scraped in 2021. Only 1,521 are unique (2,197 exact duplicates) — [Kaggle](https://www.kaggle.com/datasets/lama122/saudi-arabia-real-estate-aqar); [Turkinass EDA](https://github.com/Turkinass/Aqar_Real_Estate_EDA); [Saudi-rental-market-intelligence](https://github.com/RaghadAlmutairi/Saudi-rental-market-intelligence)
  - Kaggle `myfaisal/riyadh-aqaar-dataset`: sheets for apartments (551), land (2,155) and villas (1,090). Licence unknown — [Kaggle](https://www.kaggle.com/datasets/myfaisal/riyadh-aqaar-dataset)
  - Kaggle `hussainalqatari/land-market-in-saudi-arabia`: Aqar land listings, 4,347 rows falling to 2,952 after dedup, mostly Riyadh — [Kaggle](https://www.kaggle.com/datasets/hussainalqatari/land-market-in-saudi-arabia/code)
  - Kaggle `mohdph/saudi-arabia-real-estate-dataset`: a 1.48 GB SQLite "Listings" table of Aqar listings, as of 2023. Separate street width/facade columns were not confirmed — [Kaggle](https://www.kaggle.com/datasets/mohdph/saudi-arabia-real-estate-dataset)
  - GitHub `samaher21/Riyadh-real-estate-Regression`: 17,963 West Riyadh house-for-sale rows from Aqar, 9 columns including street width — [GitHub](https://github.com/samaher21/Riyadh-real-estate-Regression)
  - GitHub `almalkiashwaq0/Analysis-of-Riyadh-s-Real-Estate-Market`: apartments, villas and land with Neighborhood, Facade, Bedrooms and street width columns. Street width was dropped for villas because of nulls — [GitHub](https://github.com/almalkiashwaq0/Analysis-of-Riyadh-s-Real-Estate-Market)
  - GitHub `MeshalAlsanariWork/Riyadh-Housing-Data-Analysis` (contents not checked) — [GitHub](https://github.com/MeshalAlsanariWork/Riyadh-Housing-Data-Analysis)
- No Hugging Face or Mendeley Riyadh listing dataset was found (search, 2026-12-12).

### Inferences
- For structural attributes that deed data lacks (street width, facade, age, floor), Aqar.fm is the only practical source. Its robots.txt and active 403 blocking mean systematic scraping would go against the site's stated crawler policy, and its ToS could not be read. A licensed data agreement, or the paid actors (with ToS risk on the user), are the realistic paths.
- The REGA ad licence number is now mandatory on every listing (next section), so it is a natural dedup and cross-platform join key. This addresses the 23–60% duplication seen in older dumps.
- Listing data is most useful in two ways: (a) district-level aggregates such as the mean street width, share of north-facing units, median age and furnishing share, added as district × type features; (b) asking-price validation. Per-property joins to deeds are unlikely without a shared identifier.

### Gaps
- Wasalt, PropertyFinder.sa, Haraj, Sakani and Dealapp were not directly inspected. Their ToS, robots.txt and full field lists, including facade, age and floor, are unverified, except for the unified Apify schema above.
- No reliable current count of Riyadh listings exists per platform. The "about 129k Saudi listings" figure for Bayut comes from a scraper vendor.
- The Aqar ToS text and any official APIs were not found. Aqar's terms page returned 403.
- Licences for the Kaggle datasets were mostly unknown or not checked.

## REGA advertising licences ("ads supply market")

### Takeaway
Since the new marketing and advertising regulation, every property ad in Saudi Arabia needs its own REGA ad licence, issued via the FAL/brokerage platform, and platforms must display the licence number and expiry. REGA publishes only aggregate counts. No district-level "ads supply" indicator was found on REI.

### Cited Findings
- The "Issue a real estate advertisement licence" service: a broker creates a licence for each ad on the REGA platform, tied to a brokerage contract and to the ad's purpose and channels. It costs 50 SAR per year, or for the length of the brokerage contract if shorter — [my.gov.sa service 20735](https://my.gov.sa/ar/services/20735); [REGA e-services](https://eservicesredp.rega.gov.sa/e-services/issuance-of-a-real-estate-advertisement-license)
- The new "Regulation for Real Estate Marketing and Advertising" requires a separate licence per ad and sets mandatory ad data. It places 15 obligations on e-platforms, including showing the licence number and expiry, bans fake ads, and repeals the 1442H ad controls — [Okaz](https://www.okaz.com.sa/economy/saudi/2246646); [Sabq](https://sabq.org/article/gCNiErN); [decree text](https://arabic.decreesa.com/p/515708/)
- Aggregates (reported via search summary):
  - The REGA site shows 112,728 licensed property ads for Q1 2026 and offers a licence-verification lookup by number — [rega.gov.sa](https://rega.gov.sa/)
  - The e-services portal cites more than 380k ad licences issued — [eservicesredp.rega.gov.sa](https://eservicesredp.rega.gov.sa/)
- The REI landing page lists no advertising or supply indicator (verified) — [REI](https://rei.rega.gov.sa/en)
- Aqar carries `rega_declared_price_sar` (the price declared in the REGA licence) and the licence expiry, according to the Apify actor schema — [Apify actor](https://apify.com/constructive_calm/saudi-real-estate-scraper.md)

### Inferences
- The licence lookup gives a per-ad verification endpoint, not a bulk supply dataset. Supply counts by district would have to be built from platform listings, deduplicated on licence number.
- The REGA-declared price, where present, may be a cleaner asking-price field than the displayed price. This is unverified.

### Gaps
- No REGA page or dataset was found that breaks down ad licences by city, district or type. "سوق العرض" (supply market) as a named REGA product was not found.
- The 112,728 Q1-2026 figure was not checked directly on the page.

## Measured gaps between asking and transaction prices in Riyadh

### Takeaway
No official or peer-reviewed measure of the asking-to-transaction gap in Riyadh was found. Only vendor and blog estimates exist: about 2–12% citywide, wider for villas and luxury homes, and up to 10–20% in some neighbourhoods.

### Cited Findings
- Blog estimates:
  - Riyadh asking prices run about 6–10% above sale prices on average (about 8%). The gap is about 4–7% for ordinary apartments and about 8–14% for villas and luxury homes. Saudi Arabia-wide it is about 6–12% — [sandsofwealth Riyadh housing prices](https://sandsofwealth.com/blogs/news/riyadh-housing-prices); [sandsofwealth Saudi](https://sandsofwealth.com/blogs/news/saudi-arabia-housing-prices)
  - Most Riyadh homes sell 2–5% below asking, and only 10–15% sell above. The source admits that no public sale-to-asking database exists — [sandsofwealth Riyadh market](https://sandsofwealth.com/blogs/news/riyadh-real-estate-market)
- Raghdan says the gap between listing and transaction prices can exceed 10–20% in some neighbourhoods, with no dataset cited (verified page) — [Raghdan](https://raghdan.sa/en/news/what-is-the-price-and-rent-per-square-meter-in-your-neighborhood-your/)
- An academic benchmark from the asking side only: Riyadh apartment listings had a median of 4,737 SAR/m² in Oct–Nov 2022 (Aqar.fm, n=4,007). This could be compared with MOJ deed medians for the same period to estimate a gap — [Baqasah 2026](https://thesai.org/Downloads/Volume17No10/Paper_44-Predicting_Apartment_Prices_from_Arabic_Online_Listings_in_Saudi_Arabia.pdf)

### Inferences
- The gap figures are not methodologically grounded. A defensible ratio would come from a fresh scrape or a licensed listing feed, aggregated to district × type × quarter and compared with the project's own MOJ-based medians.
- Expect the gap to vary by type: the villa gap is larger than the apartment gap.

### Gaps
- No REGA, SAMA, GASTAT or academic study measuring the Riyadh asking-to-transaction ratio was found.
- The sandsofwealth figures are unsourced blog estimates.
