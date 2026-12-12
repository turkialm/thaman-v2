# Riyadh residential price drivers and macro/credit data sources (state as of 2026-12-12)

Scope note: about 20 tool calls. "Verified" means I opened the primary page or a search result quoted it directly. "Second-hand" means press or law-firm reporting. Items marked [UNVERIFIED-KNOWLEDGE] come from background knowledge and were not checked in this session. Several primary pages could not be fetched: saudigazette returned 402, tamimi.com returned 307, and the Knight Frank PDF was over 10 MB.

## 1. Population and demographics (GASTAT Census 2022, DataSaudi)

### Takeaway
I found no public district-level (حي) population table for Riyadh city from Census 2022. What is public is national, regional and governorate totals. A finer source may be coming: GASTAT mentions a 2026 data collection on population within Riyadh's development-protection boundary.

### Cited Findings
- Census 2022: KSA population about 32.2 million. Riyadh, Makkah and Eastern Province together hold 68%. Riyadh region has 2,273.2 thousand households, split Saudi and non-Saudi. — [Argaam](https://www.argaam.com/en/article/articledetail/id/1647819); [Asharq Al-Awsat](https://english.aawsat.com/gulf/4358341-saudi-population-32-million-51-under-30)
- Census reference date 2022-05-10. Riyadh governorate figures by sex and age are given (about 4.43M male, 2.58M female). No district breakdown. — [citypopulation.de](https://www.citypopulation.de/en/saudiarabia/admin/ar_riyāḍ/0101__ar_riyāḍ) (aggregator, second-hand)
- Census fieldwork was approved to start 2022-05-09. — [GASTAT](https://stats.gov.sa/en/w/saudi-arabia-s-fifth-housing-and-population-census-is-approved-to-commence-on-may-9-2022-shawwal-8-1443-)
- GASTAT has an Open Data section and a page mentioning 2026 data collection on "population within the development protection boundaries of Riyadh". I did not open the dataset itself. — [GASTAT tag page](https://www.stats.gov.sa/en/tags/population?page=1)
- An ESCWA session deck describes GASTAT's thematic and geospatial census analysis roadmap. — [UNESCWA PDF](https://www.unescwa.org/sites/default/files/event/materials/session%206%20-%20developing%20road%20map%20for%20thematic%20analysis%20%28KSA%29.pdf)

### Inferences
- For district population, a proxy may be needed: building-footprint counts or volume (see section 5) times persons per dwelling, calibrated to the governorate total.
- Census 2022 is a single snapshot, so at most it gives a static district feature, not a time-varying one.

### Gaps
- I did not confirm whether GASTAT's GIS portal or DataSaudi publishes census statistics at district or block level for Riyadh. Next step: check the census portal portal.saudicensus.sa [UNVERIFIED-KNOWLEDGE] and datasaudi.sa directly.
- I did not check licence terms for GASTAT tables.

## 2. Supply (permits, open data, off-plan, pipeline)

### Takeaway
I found no bulk, downloadable Riyadh building-permit dataset. Balady offers only a lookup for one permit at a time. MoMAH publishes national permit counts every six months. Riyadh Municipality's open-data page lists infrastructure and parks datasets, not permits.

### Cited Findings
- Balady "building permit inquiry" covers permits from all municipalities, looked up one at a time. — [Balady](https://balady.gov.sa/en/services/building-permit-inquiry) (verified via search snippet)
- Balady open data is published on the Saudi Open Data Platform under a Creative Commons licence. The Ministry does not guarantee it will stay available. — [Balady open data](https://www.balady.gov.sa/en/open-data)
- MoMAH: more than 34,000 building permits issued nationally in H1 2026, of which more than 28,000 residential. No Riyadh split. — [MoMAH](https://momah.gov.sa/en/news/ministry-municipalities-and-87); [Zawya](https://www.zawya.com/en/projects/saudi-ministry-issues-over-34000-building-permits-in-first-half-of-2026-411454)
- Riyadh Municipality data sets page (verified directly; page footer "Last Updated 04/09/2026"). Page 1 of 3 lists:
  - park facilities and contents
  - sports fields
  - trees and shrubs
  - gardens and green spaces (areas)
  - lighting maintenance
  - road maintenance
  - municipal assets (type and location)
  - bridges and tunnels
  - predictive alerts

  The page shows no formats or update dates per dataset and has no permit or district dataset. It links to od.data.gov.sa. — [alriyadh.gov.sa data sets](https://www.alriyadh.gov.sa/en/data-sets); [Open Government Data](https://www.alriyadh.gov.sa/en/content/government-open-data)

### Inferences
- The most usable open supply-side features from the municipality are probably green-space area and park facilities, if they carry district or coordinate fields (not checked).
- Permit counts by district may need a formal data request to MoMAH or the municipality.

### Gaps
- Wafi off-plan project register (REGA/Wafi): I did not research project lists or coordinates this session.
- Housing pipeline counts by district: no source found.
- Pages 2 and 3 of the Riyadh data sets: not opened.

## 3. Land policy (White Land Tax, land release, Tawazoun, rent freeze, Real Estate Registry)

### Takeaway
2025 brought five dated policy shocks in Riyadh:
- **March 2025:** land release (81.48 km² in total)
- **May to August 2025:** White Land Tax overhaul, with tiered rates up to 10% and Riyadh zones announced 2025-08-27
- **September 2025:** Tawazoun launch, with plots at SAR 1,500/m² or less
- **2025-09-25:** five-year rent freeze
- **December 2025:** Tawazoun lottery of 10,024 plots in eight named districts

All of these can be used as dated step or interaction features.

### Cited Findings
**Land release (north Riyadh)**
- Crown Prince directive dated about 2025-03-29 to 31, not April. It brings the total developable area to 81.48 km²: 48.28 km² previously released plus new zones of 17 km² (north) and 16.2 km². — [Saudi Gazette](https://saudigazette.com.sa/article/650536); [Gulf News](https://gulfnews.com/business/property/saudi-crown-prince-orders-real-estate-reforms-caps-land-prices-to-stabilise-riyadh-market-1.500078195); [Arab News](https://www.arabnews.pk/node/2595283/business-economy); [Eye of Riyadh](https://www.eyeofriyadh.com/news/details/crown-prince-takes-action-to-balance-real-estate-sector-in-riyadh)
- Conditions on buyers:
  - 10-year ban on selling, leasing or mortgaging the plots, except loans to build on them
  - undeveloped land is reclaimed at the original price
  - government to supply 10k–40k plots a year for five years at SAR 1,500/m² or less

  Formalised later in the Umm Al-Qura gazette. — [Saudi Gazette](https://saudigazette.com.sa/article/650536); [Umm Al-Qura](https://www.uqn.gov.sa/details?p=27093)

**White Land Tax**
- Dates (sources conflict):
  - Cabinet approval reported 2025-04-29
  - Resolution No. 758 / Royal Decree M/244, gazetted 2025-05-12
  - implementing regulations published in Umm Al-Qura 2025-08-22 (another source says 2025-07-10)
  - Riyadh zones announced by the Minister 2025-08-27

  — [Deloitte](https://www.deloitte.com/middle-east/en/services/tax/perspectives/recent-amendments-to-the-saudi-white-land-tax-law.html); [KPMG](https://kpmg.com/sa/en/home/insights/2025/09/tax-flash-publication-of-implementing-regulations-for-white-land-tax.html); [Al Tamimi via Mondaq](https://www.mondaq.com/saudiarabia/property-taxes/1688784/white-land-tax-in-saudi-arabia-implementing-regulations-and-riyadh-roll-out); [DLA Piper](https://www.dlapiper.com/en/insights/publications/gulf-tax-insights/2025/gulf-tax-insights-may-2025/saudi-arabia-amends-white-land-levy-law)
- Rates and threshold:
  - Tier 1: 10% of land value a year
  - Tier 2: 7.5%
  - Tier 3: 5%
  - one source adds Tier 4 at 2.5% and 0% outside zones
  - applies to holdings of 5,000 m² or more (single or combined) inside urban zones
  - rules for vacant buildings were due within a year (by about May 2026)

  — [KPMG](https://kpmg.com/sa/en/insights/tax-insights/tax-flash-publication-of-implementing-regulations-for-white-land-tax.html); [Argaam](https://www.argaam.com/en/article/articledetail/id/1838229); [Saudi Gazette](https://www.saudigazette.com.sa/article/651409)
- Districts reported in the 10% tier include Al-Malqa, Hittin, Al-Nakhil, Al-Yasmin, Al-Sahafa, Al-Sulaimaniyah "and surrounding". This is a law-firm summary, second-hand; the official zone map was not seen. — [Mondaq / Al Tamimi](https://www.mondaq.com/saudiarabia/property-taxes/1688784/white-land-tax-in-saudi-arabia-implementing-regulations-and-riyadh-roll-out); [Saudi Gazette zones article](https://saudigazette.com.sa/article/654493/SAUDI-ARABIA/Saudi-Arabia-introduces-new-white-land-tax-zones-in-Riyadh) (paywalled to the fetcher)

**Tawazoun (توازن)**
- RCRC platform launched about 2025-09-14 to sell residential plots at SAR 1,500/m² or less. Eligibility:
  - married, or aged 25 or over
  - owns no property
  - at least 3 years living in Riyadh

  — [Enterprise](https://enterpriseam.com/ksa/2025/09/14/tawazoun-launched-to-offer-residential-plots-at-capped-prices/); [Argaam](https://www.argaam.com/en/article/articledetail/id/1842592); [Saudi Gazette](https://saudigazette.com.sa/article/654916/SAUDI-ARABIA/Riyadh-housing-platform-launched-to-offer-residential-land-at-SR1500-per-sqm)
- Lottery about 2025-12-11 (results reported 2025-12-17/18): 10,024 plots of 300 m² each, 6.38M m² in total. Districts: Al-Qirawan, Al-Malqa, Al-Nakheel, Al-Narjis, Namar, Al-Rimayah, Al-Rimal, Al-Janadriyah. Saudi Gazette says prices are up to 84% below market. — [Argaam results](https://www.argaam.com/en/article/articledetail/id/1866805); [Argaam qualified applicants](https://www.argaam.com/en/article/articledetail/id/1857342); [Saudi Gazette](https://saudigazette.com.sa/article/657525/SAUDI-ARABIA/Saudi-Arabia-offers-Riyadh-land-at-up-to-84-discount-to-stabilize-real-estate-market)

**Rent freeze**
- Effective 2025-09-25 for five years (to 2030) inside Riyadh's urban boundary. Covers residential and commercial, existing and new contracts. Rules:
  - vacant, previously leased units are fixed at the last Ejar contract value
  - new units are fixed at the first agreed rent
  - fines up to 12 months' rent
  - REGA can extend the scheme to other cities

  — [Saudi Gazette](https://saudigazette.com.sa/article/655270); [King & Spalding](https://www.kslaw.com/insights/articles/saudi-arabia-introduces-rent-controls-and-automatic-lease-renewal); [Arab News](https://www.arabnews.com/node/2616697); [Khaleej Times](https://www.khaleejtimes.com/world/gulf/saudi-arabia-freezes-rent-hikes-riyadh-5-years)
- Context: GASTAT reported residential rents up 7.6% year on year (August 2025 release). — [Khaleej Times](https://www.khaleejtimes.com/world/gulf/saudi-arabia-freezes-rent-hikes-riyadh-5-years)

**Real Estate Registry (REGA, rer.sa)**
- Riyadh districts are added in phases, each in a REGA announcement that lists the districts and start date. Announcements include:
  - 10 districts (start 28 Safar)
  - 7 districts
  - 8 south/west districts (phase three)
  - 8 east districts (17 Dhul Hijjah)
  - 5 districts (21 Ramadan)
  - 11 districts (22 Muharram)
  - 4 Riyadh plus 13 Diriyah districts
  - 58 districts across Riyadh, Diriyah and Muzahimiyah
  - 48 districts across Riyadh, Dammam and Madinah
  - about October 2025: 115 districts across Riyadh, Qassim and Eastern, plus a 90-day grace period in Riyadh province

  — [REGA 10 districts](https://rega.gov.sa/en/media-center/news-announcements/rega-announces-launch-of-title-registration-in-10-districts-of-riyadh-city-starting-28-safar/); [REGA 8 east](https://rega.gov.sa/en/media-center/news-announcements/rega-announces-start-of-real-estate-registration-in-eight-districts-in-east-riyadh-beginning-17-dhul-hijjah/); [REGA 11 districts](https://rega.gov.sa/en/media-center/news-announcements/rega-announces-start-of-registration-in-11-districts-in-riyadh-city-beginning-22-muharram/); [REGA 58 districts](https://rega.gov.sa/en/media-center/news/rega-announces-launch-of-real-estate-registry-operations-for-58-districts-in-riyadh-city-and-the-governorates-of-al-diriyah-and-al-muzahimiyah); [REGA 8 south/west](https://rega.gov.sa/en/media-center/news-announcements/rega-8-districts-in-south-and-west-riyadh-added-to-real-estate-registry-under-phase-three/)

### Inferences
- Useful features: a district "registry-active since date" dummy (affects transaction recording and visibility), a WLT tier per district, a Tawazoun-district dummy from 2025-12, and a post-2025-09-25 regime dummy, since the rent cap compresses yields and may weigh on prices.
- The Tawazoun districts overlap the WLT 10% districts (Al-Malqa, Al-Nakheel). Both shocks hit north Riyadh at the same time, so their effects are hard to separate.

### Gaps
- Official WLT zone polygons or district lists by tier were not obtained. The ministry map and white-lands portal are not checked.
- District names inside the 17 km² and 16.2 km² north release zones were not found.
- The full Hijri-to-Gregorian list of registry dates by district was not compiled; each REGA page needs opening.
- 2026 changes to the rent freeze, WLT billing, or later Tawazoun rounds were not checked.

## 4. Transport and amenities

### Takeaway
Riyadh Metro has 6 lines, 176 km and 85 stations, opened in three dated waves. Station-proximity features are well supported. Knight Frank (October 2025) measured large near-station premia, which vary by district.

### Cited Findings
- Opening waves:
  - Blue (L1), Yellow (L4) and Purple (L6): 2024-12-01
  - Red (L2) and Green (L5): 2024-12-15
  - Orange (L3, Madinah Rd): 2025-01-05

  — [Arab News](https://www.arabnews.com/node/2583142); [Railway Gazette](https://www.railwaygazette.com/metro/riyadh-metro-red-and-green-lines-open-to-passengers/68016.article); [Gulf Business](https://gulfbusiness.com/2024/transport/riyadh-metro-red-green-lines-opening-full-operation/); [Gulf News](https://gulfnews.com/world/gulf/saudi/watch-riyadh-metro-begins-operations-aims-to-transform-urban-mobility-in-saudi-arabia-1.1733044929100)
- 6 lines, 176 km, 85 stations, 4 major hubs. — [Semafor](https://semafor.com/article/12/02/2024/gridlocked-riyadh-finally-launches-85-station-metro-system)
- Line numbering varies between sources. — [Wikipedia](https://en.wikipedia.org/wiki/Riyadh_Metro)

**Knight Frank, "The value of access: Measuring the impact of Riyadh Metro on real estate" (October 2025)**
- Method: compares 2Q2023 with 2Q2025, homes within a 15-minute walk of stations against homes farther away in the same district. Districts: Tuwaiq, Al Yarmuk, Al Malqa.
- Results:
  - Al Yarmuk near-station villas +78% against +22% farther away
  - Al Malqa near-station +20%, 6 pp less than farther properties (mature district)
  - apartments about +SAR 96/m² per 500 m closer to a station (Arab News figure; not checked against the PDF)
  - about 1.5M residents (about 18% of the city) live within a 15-minute walk

  — [Knight Frank newsroom](https://www.knightfrank.ae/newsroom/article/2025/10/impact-of-riyadh-metro-on-real-estate); [PDF](https://www.knightfrank.ae/site-assets/pdf/the-value-of-access-measuring-the-impact-of-riyadh-metro-on-real-estate-2025.pdf) (too large to fetch); [Enterprise](https://enterpriseam.com/ksa/2025/10/26/riyadhs-metro-premium-lifts-residential-prices-by-up-to-78-knight-frank/); [Arab News](https://www.arabnews.com/node/2619784/amp)
- Earlier Knight Frank Riyadh Metro report (2018, a forecast). — [PDF](https://content.knightfrank.com/research/1546/documents/en/riyadh-metro-2018-5615.pdf)
- Riyadh Municipality publishes gardens and green-space and park-facility datasets. — [alriyadh.gov.sa](https://www.alriyadh.gov.sa/en/data-sets)

### Inferences
- Model features: distance from district centroid to the nearest station, the line's opening date, and a post-opening interaction. Expect heterogeneous effects, larger in less mature districts (Knight Frank).

### Gaps
- No official station coordinates file was located. Possible sources [UNVERIFIED-KNOWLEDGE]: OpenStreetMap (railway=station, network Riyadh Metro), RCRC or the Darb app.
- Ridership by station: no source found.
- Bus network (about 80+ routes): not researched.
- Ministry of Education school locations and ratings, hospitals, King Salman Park, and megaproject opening dates: not researched due to the call budget.

## 5. Satellite and remote sensing

### Takeaway
I did not verify any of these in this session. All items below are [UNVERIFIED-KNOWLEDGE] and should be checked before use.

### Cited Findings
- (none verified this session)

### Inferences
- Candidate layers, all global, which should include Riyadh: VIIRS DNB monthly and annual night lights (NASA Black Marble VNP46, EOG at Colorado School of Mines); Microsoft Global ML Building Footprints (ODbL); Google Open Buildings v3 and 2.5D temporal heights (CC BY 4.0, Africa/Asia/LatAm coverage, Middle East inclusion to be checked); Overture Maps buildings theme (mixed ODbL/CDLA); MODIS/Landsat land surface temperature; JRC GHSL built-up surface (5-year epochs, 10–100 m).

### Gaps
- Coverage of Riyadh in Google Open Buildings and the exact licences were not checked.
- No Riyadh-specific study linking any of these layers to prices was found.

## 6. Macro and credit (SAMA mortgages, SAIBOR, policy rate, GASTAT REPI)

### Takeaway
SAMA's monthly bulletin gives national new residential mortgages to individuals (banks and finance companies: values and contract counts) by month. These fell sharply through H2 2025. The repo rate was cut from 5.00% to 4.25% across Sep–Dec 2025. GASTAT's REPI is quarterly with a Riyadh-region series.

### Cited Findings
**Mortgages (SAMA via Argaam)**
- 2024: SAR 91.1B; 122,300 bank–individual contracts. — [Argaam](https://www.argaam.com/en/article/articledetail/id/1786633)

| Month (2025) | Bank mortgages to individuals | Change y/y | Other figures | Source |
|---|---|---|---|---|
| Jan | SAR 10.5B | +39% | | [Argaam](https://www.argaam.com/en/article/articledetail/id/1794410) |
| Feb | SAR 8.9B | +28% | 11,800 contracts | [Argaam](https://www.argaam.com/en/article/articledetail/id/1803887) |
| Mar | SAR 8.4B | +10% | | [Argaam](https://www.argaam.com/en/article/articledetail/id/1810419) |
| May | SAR 7.4B | -4% | | [Argaam](https://www.argaam.com/en/article/articledetail/id/1824866) |
| Jun | SAR 5.3B | | Finance companies about SAR 169M | [Argaam](https://www.argaam.com/en/article/articledetail/id/1833809) |
| Jul | SAR 6.4B | -9% | about 8,600 contracts | [Argaam](https://www.argaam.com/en/article/articledetail/id/1839990) |
| Aug | SAR 5.9B | -11% | 8,000 contracts | [Argaam](https://www.argaam.com/en/article/articledetail/id/1846813) |
| Sep | SAR 5.8B | -15% | Finance companies SAR 206M | [Argaam](https://www.argaam.com/en/article/articledetail/id/1854904) |
| Oct | SAR 5.55B | -32% | | [Argaam](https://www.argaam.com/en/article/articledetail/id/1862881) |
| Nov | | | 6,800 contracts; average loan SAR 660k (-14% y/y); finance companies about SAR 301M (2-year high) | [Argaam](https://www.argaam.com/en/article/articledetail/id/1869819) |

- June 2026: SAR 5.7B (+7% y/y). — [Argaam](https://www.argaam.com/en/article/articledetail/id/1925164) (search snippet)
- Primary source: SAMA Monthly Statistical Bulletin (PDF/XLS). Example: [Monthly Bulletin Aug 2025](https://www.sama.gov.sa/en-US/EconomicReports/MonthlyStatistics/Monthly_Bulletin_Aug_2025.pdf). National only; no regional split is reported in the press.

**Policy rate (SAMA repo)**
- 2025-09-17: 5.00% to 4.75%. — [Argaam](https://www.argaam.com/en/article/articledetail/id/1843919)
- 2025-10-29: cut 25 bp. — [Argaam](https://www.argaam.com/en/article/articledetail/id/1854079)
- 2025-12-10: to 4.25% (reverse repo 3.75%). — [Argaam](https://www.argaam.com/en/article/articledetail/id/1865280); [SAMA](https://www.sama.gov.sa/en-US/MediaCenter/News/Pages/news-1124.aspx)
- 2026 decisions were not checked.

**SAIBOR**
- 3M SAIBOR end-of-year: 4.89% (2025), 5.52% (2024), 6.32% (2023). Aggregator, not verified against SAMA. — [Focus Economics](https://www.focus-economics.com/country-indicator/saudi-arabia/interest-rate-1)

**GASTAT Real Estate Price Index (REPI)**
- Quarterly, base 2023 [UNVERIFIED-KNOWLEDGE re base]. Released as a PDF bulletin plus Excel. Example: [RPI Q1 2025 EN](https://www.stats.gov.sa/documents/20117/2435267/RPI+Q1+2025+EN.pdf/6385a45f-e30d-5744-0b2d-661512e15bec)
- Q2 2025: +3.2% y/y; Riyadh region 3.6%. — [Argaam](https://www.argaam.com/en/article/articledetail/id/1832785); [Arab News](https://www.arabnews.pk/node/2619526)
- Q3 2025:
  - headline +1.3% y/y, the slowest since 1Q2022
  - residential -0.9% y/y (apartments -1.7%, land -0.9%)
  - residential q/q -1.1% (villas -2.5%)
  - Riyadh region +1.0%

  — [Argaam](https://www.argaam.com/en/article/articledetail/id/1851033); [Saudi Gazette](https://saudigazette.com.sa/article/655872/SAUDI-ARABIA/Real-estate-inflation-slows-to-13-in-Q3-2025); [Arab News](https://www.arabnews.pk/node/2619526); [Enterprise](https://enterpriseam.com/ksa/2025/10/21/real-estate-prices-see-slowest-rise-in-two-years-in-3q/)
- Q4 2025: headline +0.7% y/y. — [Argaam](https://www.argaam.com/en/article/articledetail/id/1873921)
- Q3 2026 (latest found): headline +1.2% y/y with a q/q decline. Details not retrieved (402). — [Saudi Gazette](https://saudigazette.com.sa/article/665577/saudi-arabia/saudi-real-estate-prices-rise-12-annually-in-q3-2026-despite-quarterly-decline)
- Non-GASTAT benchmark: Riyadh average apartment price SAR 6,160/m² in Q3 2025, +7.5% y/y. — [Arabian Business citing Cavendish Maxwell](https://www.arabianbusiness.com/industries/real-estate/saudi-property-market-shifts-as-riyadh-hits-4-7bn-jeddah-stabilises-and-dammam-surges)

### Inferences
- The mortgage slowdown (from 2025-H2) and the rate cuts (from 2025-09) are national, time-varying features. They have no district variation, so in the model they act mainly as quarter effects.
- REPI for the Riyadh region gives a sanity check on the model's citywide drift. Note that the REPI index rose while the transaction average (Cavendish Maxwell) diverged in Q3 2025.

### Gaps
- SAMA open-data XLS series codes and a direct link were not verified.
- No daily SAIBOR history source was confirmed.
- REPI Riyadh residential subcomponents for Q3 2026 were not retrieved.

## 7. Evidence of measured price effects in Riyadh

### Takeaway
The only rigorous-ish quantified driver effect found is Knight Frank's metro study (section 4). Policy effects (WLT, Tawazoun, rent freeze) are so far described only as direction or as aggregates in the press.

### Cited Findings
- Metro premium: up to +78% versus +22% (Al Yarmuk villas); about SAR 96/m² per 500 m for apartments. — [Knight Frank](https://www.knightfrank.ae/newsroom/article/2025/10/impact-of-riyadh-metro-on-real-estate); [Arab News](https://www.arabnews.com/node/2619784/amp)
- After the reforms, residential REPI turned negative y/y in Q3 2025. — [Saudi Gazette](https://saudigazette.com.sa/article/655872/SAUDI-ARABIA/Real-estate-inflation-slows-to-13-in-Q3-2025)
- Analysts worried the rent freeze could depress valuations. Opinion, not measured. — [Khaleej Times](https://www.khaleejtimes.com/world/gulf/saudi-arabia-freezes-rent-hikes-riyadh-5-years)

### Inferences
- Before-and-after REPI and mortgage data are consistent with cooling after the reforms. Attribution is confounded with high rates, which only began to ease in late 2025.

### Gaps
- No academic or hedonic study isolating WLT, Tawazoun or rent-freeze effects by district was found.
