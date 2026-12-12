# Riyadh / Saudi residential price modelling literature (2018–2026): benchmarks, datasets, drivers, AVM standards

Legend: **[PR]** = peer-reviewed. **[GREY]** = grey literature (thesis, preprint, consultancy, GitHub). **[V]** = verified (I read the paper, abstract or page myself). **[2H]** = second-hand (taken from another paper's review table or a search snippet). Accuracy figures are copied exactly as stated, with the validation type.

Context for benchmarking: the THAMAN AVM predicts price/m² for apartments, villas, residential plots and residential buildings from district × type lagged medians plus spatial features. Its honest **out-of-time** MedAPE is about 16–22%.

## Q1. Papers modelling Riyadh / Saudi residential prices (methods, data, features, validation, accuracy)

### Takeaway
The published Saudi work is thin and mostly uses random train/test splits on small samples, usually Aqar listings or a single slice of Ministry of Justice (MOJ) deeds. Among the work I found, I could verify only one peer-reviewed out-of-sample test that is stricter than a random split: Baqasah (2026) held out an entire city and reported MAPE 20.2%, against 7.0% on a random split. No peer-reviewed Saudi paper I found reports an out-of-time MedAPE. Most reported R² values (0.65–0.91) come from random splits and are not comparable with THAMAN's out-of-time 16–22% MedAPE. The closest comparators are grey-literature student projects on MOJ open data: a random-split median % error of 25.7% (Nawaf58), and a 2024→2025 out-of-time test reported only relative to a median baseline (Haya Saleh).

### Cited Findings

**Peer-reviewed: Riyadh / Saudi prediction models**

- **Baqasah, A. M. (2026). "Predicting Apartment Prices from Arabic Online Listings in Saudi Arabia: Gradient Boosting with Structural, Locational and Text-Derived Features." IJACSA 17(10).** [PR][V]
  - Data: 19,971 Aqar.fm for-sale apartment listings. Cleaning removed 25.2% of records, mainly duplicate ads, leaving 14,934 listings concentrated in Jeddah, Riyadh and Dammam.
  - Features: 50 binary features extracted from the Arabic free text with spelling-variant-aware keyword rules, plus structural and locational features.
  - Models and validation: MLR, ridge, RF, LightGBM and XGBoost, fitted on log price. Model selection used 5-fold **grouped** cross-validation, grouped by description so that duplicate ads cannot fall on both sides of a split.
  - Results (LightGBM, test set): MAE 69,985 SAR (95% bootstrap CI 65,005–75,683) and MAPE 9.3%, against 93,161 SAR and 12.9% for MLR.
  - Feature ablation: location features cut MAE from 134,218 to 73,645 SAR. Building text cut it a further 4.9%, to 70,016 SAR. Neighbourhood-service text added nothing.
  - **Held-out-city test: MAPE 20.2%, against 7.0% on a random split; R² −0.28.**
  - Interpretation uses permutation importance and TreeSHAP.
  - Its Table I is the best available review of Saudi and Gulf studies.
  - [IJACSA PDF](https://thesai.org/Downloads/Volume17No10/Paper_44-Predicting_Apartment_Prices_from_Arabic_Online_Listings_in_Saudi_Arabia.pdf)
- **Ezzeldin, M. R. & Abouagwa, M. (2025). "Predicting Housing Prices in Riyadh: A Comparative Analysis on Machine Learning and Hedonic Regression." Innovation in Statistics and Probability 1(2):26–44. DOI 10.64389/isp.2025.01220.** [PR][V]
  - Data: 2,997 residential units from Aqar, collected in Q3 2024, across five Riyadh districts.
  - Features: 12 locational and structural features.
  - Validation: random 70/30 split (2,097 train / 900 test). ANN hyperparameters were tuned with 5-fold CV.
  - Test results:

    | Model | R² | RMSE | MAE |
    |---|---|---|---|
    | RF | 0.9065 | 0.1911 | 0.1353 |
    | ANN | 0.8968 | 0.2008 | 0.1450 |
    | Hedonic regression | 0.8034 | 0.2673 | 0.1970 |

    The RMSE and MAE are on a log or transformed scale, so they are not in SAR.
  - RF feature importance: North Riyadh 0.769, West Riyadh 0.613, building type 0.181, entrances 0.171, size 0.127.
  - Not out-of-time: a single cross-section.
  - [PDF](https://pdfs.semanticscholar.org/ad2a/a694b1dbf25095481b4c8cb8513d7bca1752.pdf); [journal page](https://sphinxsp.org/journal/index.php/isp/article/view/20)
- **Louati, A., Lahyani, R., Aldaej, A., Aldumaykhi, A. & Otai, S. (2022). "Price forecasting for real estate using machine learning: A case study on Riyadh city." Concurrency and Computation: Practice and Experience 34(6). DOI 10.1002/cpe.6748.** [PR][V abstract; metrics 2H]
  - Data: 5,946 land parcels in northern Riyadh, from GeoTech's DAAL portal (MOJ-derived), scraped for Jan 2018–Dec 2020.
  - Models: decision tree, RF and linear regression; random 70/30 split.
  - Results: RF best, with MAE 233,182 SAR, MSE 1.95×10¹¹ and median SE 110,526. DT had MAE 282,774 and LR had MAE 306,315.
  - The authors limit their conclusions to north Riyadh.
  - This is the closest peer-reviewed analogue to THAMAN's residential-plot segment.
  - [Elsevier Pure record](https://psau.sa.elsevierpure.com/en/publications/price-forecasting-for-real-estate-using-machine-learning-a-case-s); metrics from [Baqasah 2026 Table I](https://thesai.org/Downloads/Volume17No10/Paper_44-Predicting_Apartment_Prices_from_Arabic_Online_Listings_in_Saudi_Arabia.pdf)
- **Alzain, E., Alshebami, A. S., Aldhyani, T. H. H. & Alsubari, S. N. (2022). "Application of Artificial Intelligence for Predicting Real Estate Prices: The Case of Saudi Arabia." Electronics 11(21):3448. DOI 10.3390/electronics11213448.** [PR][V]
  - Data: Aqar listings (Kaggle), collected 25–28 Jan 2021. Riyadh 959, Jeddah 430, Dammam 656, Al-Khobar 1,673 records.
  - Features: about 20 house features, including front, size, age, rooms, pool, basement and elevator.
  - Model: MLP with two hidden layers of 15 neurons, trained with Levenberg–Marquardt; random 70/30 split.
  - Testing Pearson R: Riyadh 83.96%, Jeddah 96.49%, Dammam 100%, Al-Khobar 94.98%. Riyadh NRMSE was 0.3326 on min-max-scaled price.
  - Internal inconsistencies:
    - The conclusions state Riyadh R = 85.96%, which does not match the tables.
    - Riyadh's train and test MSE are identical.
    - The introduction mentions Shenzhen data.
  - Weak benchmark.
  - [MDPI](https://www.mdpi.com/2079-9292/11/21/3448)
- **Alshammari, T. (2023). "Evaluating machine learning algorithms for predicting house prices in Saudi Arabia." ICSCA 2023, IEEE. DOI 10.1109/ICSCA57840.2023.10087486.** [PR conference][2H]
  - Data: 59,846 MOJ open-data transaction records from all Saudi cities, Jan–Apr 2022. The paper reduced 13 columns to 6.
  - Models: RF, decision tree and regression; random 70/30 split.
  - Results: RF best, with R² 0.65 and MAE 81,000 SAR. DT had R² 0.30 and MAE 502,000; LR had R² 0.06 and MAE 670,000.
  - Price-per-m² and area dominate feature importance.
  - Source: [Baqasah 2026 Table I](https://thesai.org/Downloads/Volume17No10/Paper_44-Predicting_Apartment_Prices_from_Arabic_Online_Listings_in_Saudi_Arabia.pdf)
  - Attribution note: the PDF table is column-scrambled. I matched rows by order and by the text's description, so some uncertainty remains. One search summary attributed the 59,846-record study to XGBoost, but my reading of the table is that XGBoost belongs to Alsulamy.
- **Alsulamy, S. (2026, online earlier). "Artificial intelligence models in real estate forecasting: a machine learning approach for sustainable urban construction in Saudi Arabia." Engineering, Construction and Architectural Management 33(6):4833–4852. DOI 10.1108/ECAM-06-2024-0796.** [PR][2H]
  - Data: Aqar.fm, z-score normalised and log-transformed.
  - Models: XGBoost, ridge and CatBoost. XGBoost was best, with R² 0.98 (train), 0.77 (validation) and 0.82 (test).
  - Split type not reported in the review table.
  - Source: [Baqasah 2026 Table I and refs](https://thesai.org/Downloads/Volume17No10/Paper_44-Predicting_Apartment_Prices_from_Arabic_Online_Listings_in_Saudi_Arabia.pdf)
- **Chikhmous, A. & Rahman, M. T. (2024). "Examining the effect of apartment attributes on their sale prices in Riyadh, Saudi Arabia." Spatial Information Research 32(4):411–424. DOI 10.1007/s41324-023-00565-7.** [PR][2H; Springer paywalled]
  - Data: 592 Riyadh apartments from online sale ads, 2019. External attributes were derived with GIS.
  - Model: hedonic regression; the semi-log form was more explanatory than the linear form.
  - Positive effects: floor area, furnishings, yards, elevators.
  - Negative effects: building age, floor level.
  - Proximity to expressways, colleges, hospitals and **future metro stations** was positive. Downtown proximity was unexpectedly negative. Olaya had the strongest positive CBD effect.
  - No R² was reported in the review.
  - Source: [Baqasah 2026 Table I](https://thesai.org/Downloads/Volume17No10/Paper_44-Predicting_Apartment_Prices_from_Arabic_Online_Listings_in_Saudi_Arabia.pdf); [Springer](https://link.springer.com/article/10.1007/s41324-023-00565-7)
- **Khrais, L. T. & Shidwan, O. S. (2023). "The role of neural network for estimating real estate prices value in post COVID-19: a case of the middle east market." IJECE 13(4):4516. DOI 10.11591/ijece.v13i4.pp4516-4525.** [PR][2H]
  - Data: 4,600 Bayut and Property Finder listings.
  - Model: ANN with 12 features; 80/10/10 split.
  - Results: R = 0.658, R² = 0.433, weakest for high-priced homes.
  - No district-level location was available.
  - Source: [Baqasah 2026 Table I](https://thesai.org/Downloads/Volume17No10/Paper_44-Predicting_Apartment_Prices_from_Arabic_Online_Listings_in_Saudi_Arabia.pdf)
- **Jumah Ibrahim Ain (2024). "Spatial Variance Modelling for Price Values of Residential Lands in Riyadh" (نمذجة التباين المكاني لقيم أسعار الأراضي السكنية في الرياض). Journal of Arabic Sciences and Humanities (Qassim Univ.) 2(4), art. 8.** [PR][V abstract]
  - Data: 61 land parcels offered for sale.
  - Models: OLS vs GWR vs MGWR. "MGWR … is distinctly better than the OLS and GWR models."
  - Finding: the highest land prices are along highway networks closest to downtown.
  - Fit statistics are not on the landing page.
  - [JASH](https://jash.qu.edu.sa/journal/vol2/iss4/8/)
- **Al-Otaibi, N. Q. S. (2017). التباين المكاني لأسعار الأراضي في مدينة الرياض. Buhuth Jughrafiya (Saudi Geographical Society).** [PR, Arabic][V abstract; just before the 2018 window]
  - Field study of residential land price/m² across Riyadh: mean 1,824 SAR, SD 745, max 3,800, min 390.
  - [e-Marefa](https://search.emarefa.net/en/detail/BIM-1432144-التباين-المكاني-لأسعار-الأراضي-في-مدينة-الرياض)

**Grey literature: theses and student projects (closest data analogues to THAMAN)**

- **Alali, F. (2026). "Graph Neural Networks Models for Real Estate Valuation in Saudi Arabia." MSc thesis, KFUPM Mathematics (supervisor A. Alfarraj).** [GREY][V abstract]
  - Data: Riyadh and Eastern Province datasets.
  - Models: XGBoost and CatBoost vs GraphSAGE.
  - Findings:
    - Tree models were strong and stable.
    - GraphSAGE was more variable.
    - Area was the top feature, then coordinates; district and city mattered less.
    - Log-transform effects were inconsistent.
  - The abstract gives no metrics. The PDF is embargoed until 21 May 2027.
  - This is the only Saudi GNN valuation study I found.
  - [KFUPM eprints](https://eprints.kfupm.edu.sa/id/eprint/144446/)
- **Nawaf58, Saudi-Real-Estate-Price-Prediction (GitHub, ~2026).** [GREY][V]
  - Data: MOJ quarterly open data for 2020Q1–2026Q2, with 2023 excluded. 1,290,582 transactions, 1,243,119 after cleaning.
  - Target: log price/m².
  - Features: district and city (target-encoded with 5-fold cross-fitting), region, log area, time.
  - Validation: **random** 80/20 split, stratified by property type.
  - Test results:

    | Model | MAE (SAR/m²) | Median % error | R² |
    |---|---|---|---|
    | Decision tree | 460 | 25.7% | 0.720 |
    | MLP | 479 | 27.4% | 0.704 |
    | Linear regression | 546 | 32.6% | 0.633 |

  - [GitHub](https://github.com/Nawaf58/Saudi-Real-Estate-Price-Prediction)
- **HayaSaleh97, saudi-property-dashboard (GitHub).** [GREY][V]
  - Data: 1.39M MOJ sales, 2020–2025, via the [civillizard Saudi-Real-Estate-Data repo](https://github.com/civillizard/Saudi-Real-Estate-Data).
  - Model: Ridge stack of XGBoost and CatBoost, "selected on 2024 data and evaluated on 2025 sales". This is an **out-of-time** test.
  - Result: MAE "22.69% lower" than a historical-median baseline. No absolute MAPE or MedAPE is reported.
  - [GitHub](https://github.com/HayaSaleh97/saudi-property-dashboard)
- **abdullrahman-ahmed, riyadh-price-prediction (GitHub).** [GREY][V]
  - Data: 131K+ Riyadh residential MOJ deals, 2023–2025. The bottom and top 1% of price/m² were trimmed. No property type is available.
  - Features: district, area, year, quarter.
  - Validation: 80/20 split, not stated as time-based.
  - Results: RF MAE 618 SAR/m² and R² 0.80; LR MAE 848 and R² 0.72; the mean baseline had MAE 1,926.
  - Importance: district 51%, area 45%.
  - [GitHub](https://github.com/abdullrahman-ahmed/riyadh-price-prediction)

**Gulf comparators (cited in Baqasah 2026 Table I)** [PR conf.][2H]

- Alburshaid & Ksantini (2024), AICTC, IEEE, DOI 10.1109/AICTC58357.2024.10735042. Bahrain scraped listings, with separate models per property type. XGBoost was best for apartments (R² 0.82, MAE 12,856 BHD; n=2,539) and land (R² 0.98, MAE 7,646; n=910). Villas failed: XGBoost R² −0.43 on n=482. [Source](https://thesai.org/Downloads/Volume17No10/Paper_44-Predicting_Apartment_Prices_from_Arabic_Online_Listings_in_Saudi_Arabia.pdf)
- Khunji & Zeki (2024), ICDABI, IEEE. 3,084 Bahrain rentals. RF best with MAE 0.1385. [Source](https://thesai.org/Downloads/Volume17No10/Paper_44-Predicting_Apartment_Prices_from_Arabic_Online_Listings_in_Saudi_Arabia.pdf)
- A University of Birmingham Dubai ML valuation paper reports RF MAPE 11%. [GREY/conf][2H, search snippet] [Birmingham record](https://research.birmingham.ac.uk/en/publications/machine-learningbased-property-valuation-for-dubai-design-impleme/)

**Methodological warning from outside Saudi Arabia**

- Ahmed & Hawkins (2026, Transportation Research Record; arXiv 2609.00375), using Rawalpindi–Islamabad and Toronto data: "Nonspatial cross validation overestimates predictive accuracy for spatial datasets." XGBoost was slightly better than RF. [PR][V abstract] [arXiv](https://arxiv.org/abs/2609.00375)

### Inferences
- THAMAN's out-of-time MedAPE of 16–22% looks reasonable against Saudi benchmarks:
  - The best comparable MOJ-based number is a **random-split** median % error of 25.7% (Nawaf58, district + area + time). A random split should be easier than out-of-time.
  - Baqasah's held-out-city MAPE of 20.2% shows how much error rises outside a random split (7.0% random → 20.2% held-out city).
  - Peer-reviewed R² values of 0.8–0.9 come from single-period random splits of listings, so they are not like-for-like.
- On MOJ data without property attributes, location (district) and area dominate in every study. Gains beyond that need attributes (text, building type), which MOJ deeds lack.
- The per-type failure in Bahrain (villas: tiny n, negative R²) is a warning for THAMAN's thin segments, such as residential buildings.
- No published Saudi study reports IAAO-style ratio statistics (COD, PRD), so THAMAN could be the first to report them.

### Gaps
- I could not read the full texts of Louati (2022), Chikhmous & Rahman (2024), Alsulamy (2026) or Alshammari (2023). Their metrics are second-hand from Baqasah's Table I, whose PDF text extraction scrambles columns.
- I found no peer-reviewed Saudi study with an explicit **out-of-time** validation reporting MAPE or MedAPE.
- A "Predicting Apartment Rental Prices in Riyadh … LLM-Augmented Arabic Text Features" paper appears on ResearchGate (id 404298820), but returned 403. Its authors and metrics are unverified. [RG](https://www.researchgate.net/publication/404298820_Predicting_Apartment_Rental_Prices_in_Riyadh_A_Machine_Learning_Approach_with_LLM-Augmented_Arabic_Text_Features)
- A hybrid GRU–MLP paper (PMC13401595) that reportedly includes Riyadh data was not checked. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13401595/)
- A Qubahan journal paper applies ARIMA to 2023 MOJ data; I did not read it. [Qubahan](https://journal.qubahan.com/index.php/qaj/article/download/1900/479/12375)

## Q2. Driver studies in Riyadh / Saudi Arabia (metro, megaprojects, white land tax, land release, amenities, schools, heat, density)

### Takeaway
Rigorous causal evidence for Riyadh drivers is scarce. Metro effects come mainly from a Knight Frank white paper (grey literature) and one hedonic paper that uses *future* station proximity. Greenspace has one KSU hedonic study with internal inconsistencies. For the white land tax there is only an announcement event study on developer stocks, plus 2026 press estimates of land price falls. I found no peer-reviewed Riyadh studies on schools, heat or megaprojects as price drivers.

### Cited Findings

**Metro**

- **Knight Frank (Oct 2025), "The Value of Access: Measuring the Impact of Riyadh Metro on Real Estate".** [GREY][V press release]
  - Villas within a 15-minute walk of a station vs further away, Q2 2023–Q2 2025:

    | District | Near station | Further away |
    |---|---|---|
    | Tuwaiq | +20% | +10% |
    | Al Yarmuk | +78% | +22% |
    | Al Malqa | +20% | not reported |

  - Apartments: SAR 96/m² more than an equivalent apartment 500 m further away, about SAR 0.19/m² per metre.
  - 1.5M of Riyadh's 8.3M residents (18%) live within a 15-minute walk of a station.
  - Data source and sample sizes are not stated.
  - [Knight Frank newsroom](https://www.knightfrank.ae/newsroom/article/2025/10/impact-of-riyadh-metro-on-real-estate)
- Press coverage of the same report: "around $5 more per square metre for every 100 metres closer"; Al Taawun prices +32%. These repeat Knight Frank and are not independent evidence. [GREY][2H] [AGBI](https://www.agbi.com/real-estate/2025/10/metro-premium-pushes-up-riyadh-house-prices/)
- Chikhmous & Rahman (2024): proximity to future metro stations was positive in a 2019 apartment hedonic model. [PR][2H] [Baqasah Table I](https://thesai.org/Downloads/Volume17No10/Paper_44-Predicting_Apartment_Prices_from_Arabic_Online_Listings_in_Saudi_Arabia.pdf)

**Greenspace and amenities**

- **Ledraa, T. & Aldubikhi, S. A. (2025). "Unveiling the Value of Green Amenities…" Buildings 15(12):2088. DOI 10.3390/buildings15122088 (KSU).** [PR][V]
  - Data: transactions matched from Suhail plans and Aqarsas sales, 2009–2024, around 133 neighbourhood greenspaces.
  - Model: log-linear OLS of ln(price/m²) on adjacency, area and time.
  - Abstract: large greenspaces on major-road edges reduce values by 2–4%; restricted-access greenspaces in affluent areas carry premiums of 10–18%.
  - Reported coefficients:
    - Minor-road subset: overlooking-park coefficient +0.40.
    - Major-road subset: −0.30 (about −26%), which contradicts the abstract's 2–4%.
    - Time trend: +0.16–0.17 log points per year.
  - No R² is reported.
  - Useful as a **data-source lead (Suhail, Aqarsas)**.
  - [MDPI](https://mdpi.com/2075-5309/15/12/2088)
- **Alawwad & Alzamil (2020). "The Real Estate Impact of Recreational Areas on the Residential Property Values in Riyadh." Int. J. Social Science Studies 8(1):33–45 (KSU).** [PR][2H]
  - Method: descriptive and comparative, not hedonic.
  - Al-Hamra district land averaged $826/m²; communities near Al-Hokair Land averaged $933/m².
  - [Redfame](https://redfame.com/journal/index.php/ijsss/article/view/4627)
- **Dano, U. L. (2025). "Analyzing the spatial determinants of housing prices in Dammam" (AHP). IJHMA 18(2):354–377. DOI 10.1108/IJHMA-07-2023-0101.** [PR][V abstract]
  - Weights: building size 0.32, proximity to transport 0.24, proximity to amenities 0.18.
  - This is expert weighting, not a market-data model.
  - [Emerald](https://emerald.com/insight/content/doi/10.1108/IJHMA-07-2023-0101/full/html)

**Land, white land tax, land release**

- **Al-Nassar, N. S. (2025). "Exploring the Nexus Between the Land and Housing Markets in Saudi Arabia Amid Transformative Regulatory Reforms." Buildings 15(18):3354. DOI 10.3390/buildings15183354.** [PR][V]
  - Data: GASTAT quarterly price indices for residential land and villas, 2014Q1–2025Q1, national.
  - Method: VECM.
  - Findings:
    - A 10% rise in land prices is associated with about a 5% rise in house prices over the long run.
    - Adjustment speeds are 17% per quarter for houses and 22% for land.
    - Land Granger-causes housing, not the reverse.
  - Supports using land price/m² lags as leading features.
  - [MDPI](https://mdpi.com/2075-5309/15/18/3354)
- **Zakaria, Ali & Awang (2019). "White Land Tax: Evidence in the Kingdom of Saudi Arabia."** [PR? venue IBIMA][2H]
  - An event study showing that real estate developer stocks underperformed around the tax announcement.
  - It measures share prices, not land prices.
  - [ResearchGate](https://www.researchgate.net/publication/330583494_White_Land_Tax_Evidence_in_the_Kingdom_of_Saudi_Arabia)
- White land tax raised to a maximum of 10% (2026). Knight Frank's Faisal Durrani: "In some extreme cases in Riyadh, we've seen land prices declining by 20 to 30 percent." [GREY press][2H] [AGBI Jul 2026](https://www.agbi.com/analysis/real-estate/2026/07/saudi-land-sales-slump-after-higher-tax-kicks-in/)
- March 2025 Crown Prince directive lifted restrictions on transactions and permits in northern Riyadh land. Reported areas conflict: 81.5 km² vs two zones totalling 33.2 km². [GREY press] [Arab News](https://www.arabnews.pk/node/2595283/business-economy); [Saudi Gazette](https://saudigazette.com.sa/article/650536/SAUDI-ARABIA/Crown-Prince-orders-key-real-estate-reforms-in-Riyadh-to-stabilize-land-and-rental-prices)
- GASTAT: residential land prices −0.9% YoY in Q3 2025 (via Argaam). [GREY][2H] [Argaam](https://weekend.argaam.com/87/en/Grayzone_pricing)
- **Komo et al. (2026). "Effectiveness of Riyadh's Urban Growth Boundaries…" Japan Architectural Review. DOI 10.1002/2475-8876.70082.** [PR][2H snippet; 403 on fetch]
  - Land prices for 97 districts, 2019–2023.
  - Local Moran's I found High–High clusters in the north and north-east.
  - Distance from the centre has a negative effect on land prices.
  - [Wiley](https://onlinelibrary.wiley.com/doi/10.1002/2475-8876.70082)
- Cardiff PhD thesis on white land and the Urban Growth Boundary in Riyadh. [GREY] [ORCA](https://orca.cardiff.ac.uk/148024/1/Thesis%20changes%20saved.pdf)
- SDL thesis: "Urban land policies, with an emphasis on undeveloped land, case study of Riyadh". [GREY] [SDL](https://drepo.sdl.edu.sa/handle/20.500.14154/66257)

**Macro drivers**

- **Sharaf, Shahen & Alharaib (2025), ERF Working Paper 1781.** COVID effects on Saudi real estate prices; government housing initiatives and infrastructure spending supported the recovery. [GREY][2H] [ERF](https://erf.org.eg/app/uploads/2025/07/1752135619_282_790560_1781.pdf)
- **SDL thesis (2025).** Macro drivers in Riyadh, Jeddah, Dammam and Madinah, 2016–2024; interest rates had the most consistent effect. [GREY][2H] [SDL](https://drepo.sdl.edu.sa/items/5990b87d-da58-4b10-9e45-488eb34021aa/full)
- **Journal of Economic Asymmetries (2025).** Panel VAR across 13 Saudi regions. [PR][2H] [QSpace](https://qspace.qu.edu.qa/handle/10576/67387)

### Inferences
- Metro distance is a defensible spatial feature. Knight Frank's gradient of about SAR 96/m² per 500 m for apartments is a sanity check for the size of THAMAN's learned metro effect, but its method is undisclosed.
- The land→housing Granger causality (Al-Nassar) supports cross-type features, for example using the plot median as a predictor for villas.
- The 2025 land release and the 2026 white-land-tax increase are regime shifts. They likely explain part of THAMAN's out-of-time error for plots in 2025–26, and they argue for regime dummies or shorter lag windows.

### Gaps
- No peer-reviewed Riyadh study isolates the effect on prices of schools, heat or urban heat islands, density, or giga-projects (Diriyah, King Salman Park, Expo 2030 sites).
- No econometric (transaction-level) study yet of the 2025 land release or the 2026 white-land-tax hike.
- I did not read the Knight Frank white paper PDF itself, only the press release.

## Q3. AVM accuracy standards and benchmarks (IAAO, Gulf/Saudi, Taqeem)

### Takeaway
The IAAO standards (AVM 2018; Ratio Studies 2013) set:
- median ratio 0.90–1.10;
- COD 5–10 for newer or homogeneous single-family areas, 5–15 for older or heterogeneous areas, and 5–20 (text) or 5–25 (table) for vacant land;
- PRD 0.98–1.03;
- PRB −0.05 to 0.05.

They endorse holdout sets, including post-calibration sales, which is out-of-time testing. I found no published AVM rules or AVM accuracy reports from Taqeem. Taqeem's only public AI/ML price-reference product I found is Marjea, for vehicles.

### Cited Findings

**IAAO Standard on Automated Valuation Models (revised and approved July 2018)** [standard][V]
- Table 2, quoted:
  - "Appraisal level for each type of property shown should be between 0.90 and 1.10."
  - "PRD's for each type of property should be between 0.98 and 1.03."
  - "PRB coefficients should generally fall between −.05 and .05. PRBs that are statistically significant and less than −0.10 or greater than 0.10 indicate significant vertical inequities."
  - "CODs lower than 5.0 may indicate sales chasing."
- COD ranges in Table 2:

  | Property type | COD range |
  |---|---|
  | Single-family, newer or homogeneous areas | 5.0–10.0 |
  | Single-family, older or heterogeneous areas | 5.0–15.0 |
  | Other residential | 5.0–20.0 |
  | Income-producing | 5.0–15.0 / 5.0–20.0 |
  | Vacant land | 5.0–25.0 |

- Section 7.4: "Sales that occur after model calibration can also be used in testing and validating the model … cross validation techniques can be used in lieu of traditional holdout samples." It also says "the COD is recommended as the variability statistic of choice."
- [IAAO AVM standard PDF](https://www.iaao.org/wp-content/uploads/Standard_on_Automated_Valuation_Models.pdf)

**IAAO Standard on Ratio Studies (approved April 2013)** [standard][V]
- Table 1-3 gives the same COD ranges as the AVM standard.
- §9.2.4 text says "The COD for vacant land should be between 5.0 and 20.0", with up to 25.0 for vacant rural or seasonal land. This conflicts slightly with the table's 5.0–25.0.
- §9.2.8 allows alternative standards "in unique, depressed, or rapidly changing markets".
- [Ratio Studies 2013 PDF](https://www.audits2.ga.gov/wp-content/uploads/2024/08/Standard_on_Ratio_Studies.pdf)
- IAAO exposure drafts of a revised Ratio Studies standard (2025; March 2026): the residential newer/homogeneous minimum COD drops from 5.0 to 4.0, and the floor for non-residential types rises to 10.0. These are drafts, not final. [IAAO change summary](https://www.iaao.org/wp-content/uploads/Ratio_Studies_ExDraft_Changes_Summary.pdf); [2026 exposure draft](https://www.iaao.org/wp-content/uploads/StandardonRatioStudies_Exposure-Mar2026.pdf)

**Taqeem**
- Taqeem (Saudi Authority for Accredited Valuers) adopts the IVS and issues sector "manuals". [IVSC case study](https://www.ivsc.org/wp-content/uploads/2021/09/Taqeemcasestudy.pdf)
- I found no Taqeem AVM-specific guidance on taqeem.gov.sa.
- Taqeem launched "Marjea", an AI/ML vehicle price-reference platform, in Oct 2025. [Taqeem news](https://taqeem.gov.sa/en/news/details/taqeem-announces-the-launch-of-marjea-vehicle-price-reference-platform-1321)
- Taqeem 2026–2030 strategy page. [Taqeem](https://www.taqeem.gov.sa/en/news/details/taqeem-launches-its-strategy-for-2026-2030-1339)

**Industry AVM benchmarks (vendor-published, not Gulf)** [GREY]
- HouseCanary: 97.6% hit rate and 2.5% median absolute error on one sample; 91.0% and 6.8% on a second. [HouseCanary](https://www.housecanary.com/accuracy/)
- PropTrack backtesting framework whitepaper. [PropTrack](https://www.proptrack.com.au/wp-content/uploads/2023/12/Whitepaper_BacktestingFramework-1.pdf)
- Dubai Land Department house price index methodology. [DLD](https://dubailand.gov.ae:443/media/qnslugbi/the-dubai-house-price-index-methodology.pdf)

### Inferences
- Read as COD, THAMAN's MedAPE of 16–22% sits roughly at or above the IAAO upper bound for heterogeneous residential (15). For vacant land, the plots segment would sit inside the 20–25 band. COD and MedAPE are not identical: COD is the mean absolute deviation from the median ratio. THAMAN should compute COD, PRD and PRB per type on the out-of-time holdout and report them against Table 2.
- §9.2.8 ("rapidly changing markets") gives a citable basis for looser targets in Riyadh's 2025–26 regime shifts.
- US vendor MedAEs of 2–7% rely on rich listing attributes and MLS data, so they are not a fair target for deed-only data.

### Gaps
- I found no published accuracy figures (MedAPE, hit rate, PE10) for any Saudi or Gulf AVM: Property Monitor, Bayut TruEstimate, Saudi bank AVMs, or any REGA/SREI tools.
- I could not confirm a reported Taqeem "Comprehensive Professional Guide" (Oct 2026), mentioned only by an unverified market report, or whether it covers AVMs.

## Q4. Theses, university repositories, KAPSARC, Arabic journals, and datasets others used

### Takeaway
Repository coverage is thin. One KFUPM MSc (GNN, embargoed), Saudi Digital Library (SDL) theses on land policy and macro drivers, a Cardiff PhD, and Arabic papers in Qassim University (QU) and Saudi Geographical Society journals are the main finds. KAPSARC provides real estate price index data but, in what I found, no price-modelling paper.

The datasets used across the literature:
- MOJ open data, raw or via the civillizard GitHub mirror;
- MOJ-derived DAAL/GeoTech;
- Aqar.fm listings;
- Bayut and Property Finder;
- Suhail plans with Aqarsas sales;
- GASTAT price indices;
- KAPSARC's index mirror.

### Cited Findings
- KFUPM: Alali (2026), GNN vs XGBoost and CatBoost on Riyadh and Eastern Province data; embargoed until 2027-05-21. [KFUPM eprints](https://eprints.kfupm.edu.sa/id/eprint/144446/)
- KSU: Ledraa & Aldubikhi (2025) [MDPI](https://mdpi.com/2075-5309/15/12/2088); Alawwad & Alzamil (2020) [KSU faculty page](https://fac.ksu.edu.sa/en/waalzamil/publication/304579); Jumah Ibrahim Ain (KSU author, QU journal, 2024) [JASH](https://jash.qu.edu.sa/journal/vol2/iss4/8/).
- Qassim University: Ezzeldin (2025) and Al-Nassar (2025), as above.
- Prince Sattam bin Abdulaziz University (PSAU): Louati et al. (2022). [Elsevier Pure](https://psau.sa.elsevierpure.com/en/publications/price-forecasting-for-real-estate-using-machine-learning-a-case-s)
- Taif University: Baqasah (2026), as above.
- Imam Abdulrahman bin Faisal University (IAU): Khrais & Shidwan (2023) [IAU Pure](https://iau.sa.elsevierpure.com/en/publications/the-role-of-neural-network-for-estimating-real-estate-prices-valu/); Dano (2025) [IAU Pure](https://iau.sa.elsevierpure.com/en/publications/analyzing-the-spatial-determinants-of-housing-prices-in-dammam-sa/).
- KAPSARC: a "Saudi Arabia Real Estate Price Index by sector/type" dataset is mirrored on Open Net Zero. No KAPSARC modelling paper was found. [Open Net Zero](https://www.opennetzero.org/king-abdullah-petroleum-studies-and-research-center-kapsarc/saudi-arabia-real-estate-price-index-by-sector-type-of-real-estate)
- GASTAT Real Estate Price Index Q3 2026: +1.2% YoY. [GASTAT PDF](https://stats.gov.sa/documents/20117/2435267/RPI+Q3+2026-EN.pdf/bb3d3d86-89c4-d57a-c6a0-c2f0995b6312?t=1792395027642)
- MOJ open-data mirror used by student projects. [civillizard/Saudi-Real-Estate-Data](https://github.com/civillizard/Saudi-Real-Estate-Data)
- Arabic: Al-Otaibi (2017), Buhuth Jughrafiya [e-Marefa](https://search.emarefa.net/en/detail/BIM-1432144-التباين-المكاني-لأسعار-الأراضي-في-مدينة-الرياض). Ain (2024) also has an Arabic title and abstract. An Arabic search for "التنبؤ بأسعار العقارات الرياض تعلم الآلة" returned only GitHub projects, with no Arabic peer-reviewed ML paper.

### Inferences
- Suhail (parcel plans) and Aqarsas (sales) are a dataset lead not yet seen in THAMAN notes, as used by Ledraa 2025. DAAL/GeoTech is the historical MOJ-derived source used for plot modelling (Louati 2022).
- Text-derived listing features are the main documented accuracy lever beyond location and area. Baqasah reports −4.9% MAE from building text, which suggests value in joining Aqar listing text to MOJ deeds where possible.

### Gaps
- I did not search Umm Al-Qura, PNU or Imam University repositories directly, nor run a full Saudi Digital Library catalogue search; search engines surfaced nothing from them.
- No KAPSARC price-modelling paper was found.
- Arabic-language ML valuation papers (e.g., in KSU journals or مجلة جامعة الملك سعود) were not found by web search and may need a direct SDL or e-Marefa query.
