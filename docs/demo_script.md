> [HYBRID UPDATE, 21 Dec 2026] Riyadh figures below are the v18 hybrid (open data only; plots priced
> by a second stack with a time-adjusted district price, apartments and villas by v18): trained on
> 7,303 district-type-quarter cells 2018–2025, 117 features (plots 124). Holdout = 215 MOJ cells of
> 2026 Q1–Q2: R² 0.7858, MedAPE 14.94% per cell (v18 alone 0.7752 / 15.61%). Per property: 24.27% on
> 3,083 individual 2026 MOJ deeds (plots 22.75%, apartments 25.76%; v18 25.08%). Older v13/v14 figures
> (14.01% on 1,980 rows, 15.45% on 479 rows) are on other holdouts and are not comparable.
>
> [UPDATE, 23 Dec 2026] Jeddah is live (Jeddah Stack v1, L1 loss, open MOJ deeds): MedAPE 15.09% on 7,594
> single 2026 Q2–Q3 deeds (apartments 13.47%, plots 18.11%) vs 16.14% for the district-median baseline. Every
> headline figure now has a district-cluster bootstrap interval (Riyadh deeds 21.6–27.5%, Jeddah 14.2–16.4%).
> Very small apartments (< 40 m²) and very large plots (Riyadh ≥ 2,000 m², Jeddah ≥ 5,000 m²) show a warning and
> read as low confidence; their price is unchanged.

# THAMAN — Graduation Defense Demo Script
## BSc Computer Science | Umm Al-Qura University | 2026

---

## Setup (before presentation)

Do this 15 minutes before the committee enters the room.

- [ ] Open browser, navigate to: https://huggingface.co/spaces/Turki-Almurahhem/thaman
- [ ] Wait for the map to fully load (the space cold-starts in ~30 sec)
- [ ] Toggle language to **Arabic** once, then back to **English** — confirm the bilingual toggle works
- [ ] Pan map to **NYC view** (map should default to NYC; if not, refresh once)
- [ ] Open `charts.html` in a second browser tab (keep it hidden behind the main tab)
- [ ] Have this script open on your phone or a second screen — not on the projector screen
- [ ] Confirm screen mirroring / projector is working before the committee sits down
- [ ] Mute your phone

**Coordinates to have ready (copy into browser console if Nominatim search is slow):**
```
NYC click target:     40.7549, -73.9840   (Midtown Manhattan)
Riyadh click target:  24.6877,  46.7219   (Downtown Riyadh / King Fahd Road)
```

---

## Narration (4.5 minutes)

---

### Step 1: NYC Prediction (1 minute)

**[Map is showing NYC. Click approximately on Midtown Manhattan — 40.7549, -73.9840]**

**English:**
> "This is THAMAN — an Automated Valuation Model for three cities (New York, Riyadh, Jeddah) that I built for my graduation project. We're starting in New York City. I'm clicking on Midtown Manhattan to get an instant property valuation."

> "I'll select building type — let's go with Elevator Condo, D4 — and enter 1,200 square feet, 15 floors, built in 1985."

> [Submit prediction — pause for result to load]

> "THAMAN returns a predicted price, a confidence band, a letter grade, and the top features driving this estimate. On the right you can see the SHAP waterfall — for this condo, neighbourhood encoding, renovation age, and unit count are among the top drivers. That's consistent with NYC real estate: where you are matters more than size alone."

> "Notice the grade is a C with a ±35% band — Manhattan is the hardest segment in the data, and the system reports that honestly instead of pretending to be confident. Confidence is segment-adaptive: a Staten Island prediction would show ±14%."

> "The comparable sales bubbles on the map show the nearest actual recorded sales — green means our estimate is close, red means we're further off. These are real deed-recorded transactions from 185,000 NYC sales, 2022 to 2026."

**Arabic (direct translation for committee members):**
> "هذا نظام ثمان — نموذج تقييم عقاري ذكي لثلاث مدن طورته كمشروع تخرج. نبدأ في مدينة نيويورك. أضغط على منتصف مانهاتن للحصول على تقييم فوري للعقار."

> "اخترت نوع البناء: شقة بمصعد، المساحة 1200 قدم مربع، 15 طابقاً، بُني عام 1985."

> "النظام يعطينا سعراً تقديرياً، نطاق ثقة، درجة تقييم، وأهم العوامل المؤثرة. المبيعات المحيطة تظهر على الخريطة بنقاط ملوّنة من سجلات المعاملات الفعلية."

**Metric to highlight:**
> "Our NYC model achieves MedAPE of 20.32% on 27,763 holdout sales — competitive with commercial AVMs like Zillow Zestimate."

---

### Step 2: City Switch to Riyadh (30 seconds)

**[Click the city-switch toggle or navigate to Riyadh mode in the UI]**

**English:**
> "Now here's what makes THAMAN distinctive — it's a dual-city system. I'll switch to Riyadh."

> [Map animates to Riyadh view with district polygons visible]

> "The same stacking architecture, the same FastAPI backend, now running on a completely different market. Saudi Arabia's real estate data is published as district-level aggregates, and the open Ministry of Justice deeds carry no property type — so the model learns from 7,303 district-type-quarter cells instead of 185,000 individual sales, all from open data."

**Arabic:**
> "الآن ننتقل إلى الرياض — وهذا ما يميّز ثمان. نفس البنية التقنية، لكن على سوق مختلف تماماً. بيانات العقارات السعودية تُنشر على مستوى الأحياء ربعياً، وليس كمعاملات فردية كما في نيويورك."

---

### Step 3: Riyadh Prediction + SHAP Drivers (1.5 minutes)

**[Click on Downtown Riyadh — coordinates 24.6877, 46.7219 — King Fahd Road area]**

**English:**
> "I'll click on the King Fahd Road corridor — one of Riyadh's prime districts. Let's select Villa, 400 square metres."

> [Submit prediction — wait for result]

> "The model returns a prediction in SAR per square metre. You can see the SHAP breakdown: district price history and the district-type encoding are the top drivers here — and the spatial grid shows this location sits about 575 metres from a metro station."

> "The Riyadh Metro opened in 2024 and is a novel infrastructure signal — the model captures the premium for proximity to metro stations, which is entirely absent from pre-2024 models."

> "Notice the confidence interval is shown in SAR/sqm, and the district choropleth layer behind the prediction is showing the metro access overlay — you can see Line 1, the busiest east-west corridor, cutting across the city."

**Arabic:**
> "أضغط على منطقة طريق الملك فهد — إحدى أهم مناطق الرياض. سأختار فيلا، 400 متر مربع."

> "النموذج يُعطينا التقدير بالريال السعودي لكل متر مربع. في تحليل SHAP: التاريخ السعري للحي وترميز نوع العقار بالحي هما أبرز العوامل — والموقع يبعد نحو 575 متراً عن محطة مترو."

> "مترو الرياض افتُتح عام 2024 وهو إشارة بنية تحتية جديدة يلتقطها النموذج — ما كان موجوداً في النماذج السابقة."

**Metrics to highlight here:**
> "Cross-validation by district — with the district price encodings computed inside each fold — gives R² = 0.61 and MedAPE = 17.4% for the served hybrid when the district's earlier prices are known, and R² = 0.36 / MedAPE = 31.2% for a district with no price history of its own. (The older 0.92 / 8.4% figure leaked each district's own price and should not be quoted, L-43.)"

> "On the holdout — 215 district cells from 2026 Q1–Q2, quarters the model never saw — R² = 0.79 and MedAPE = 14.9%. That is per district cell. I'll explain the gap in a moment, but the short answer is: the holdout is a new-quarter stress test, not a random sample."

> "Per property it is harder: on 3,083 individual 2026 deeds the served model scores MedAPE 24.3% (plots 22.7%, apartments 25.9%), and 81.9% of real deed prices fall inside its 80% price range, which is narrow where the district's earlier deeds agree (apartments ±36%) and wide where they do not."

> "How precise is 24.3%? Deeds of one district share their errors, so I resampled districts, not deeds: the 95% interval is 21.6 to 27.5%. A one-point change on one test split is inside that noise, which is why every model change is judged on the mean of three seeds on identical rows."

> [Optional: enter an apartment of 30 m²] "For sizes the open deeds barely cover — apartments under 40 m², plots of 2,000 m² or more — past errors were two to three times the usual, so the app keeps the price but warns and shows low confidence."

---

### Step 3b: Jeddah (30 seconds, optional)

**[Switch the city to Jeddah. Click an inner district, choose Apartment, 180 m²]**

**English:**
> "Jeddah has plenty of open single deeds, so its model learns from 89,823 individual sales instead of district cells, with the same stack. On 7,594 deeds of 2026 Q2–Q3 it misses by a median 15.1% (interval 14.2–16.4%), against 16.1% for simply repeating the district's recent median. The gain is on plots (18.1% vs 22.0%); on apartments the district median is already as good, and the dashboard says so."

**Arabic:**
> "في جدة صكوك وزارة العدل الفردية كثيرة، فالنموذج يتعلم من 89,823 صفقة فردية بنفس البنية. على 7,594 صكاً من الربعين الثاني والثالث 2026 الخطأ الوسيط 15.1% (فترة الثقة 14.2–16.4%) مقابل 16.1% لو كررنا وسيط الحي. المكسب في الأراضي (18.1% مقابل 22.0%)، أما الشقق فوسيط الحي مقارب للنموذج."

---

### Step 4: Analytics Dashboard (30 seconds)

**[Switch to second browser tab — charts.html]**

**English:**
> "Finally, the analytics dashboard. This shows model performance broken down by NYC borough and price tier."

> "Notice the Staten Island paradox: the worst per-borough R² but the best MedAPE at 14.4%. That's because Staten Island has very low price variance; the model's absolute errors are small, but R² penalises a low-variance target. MedAPE is the right metric for a user-facing AVM."

> "Manhattan is the hardest market at 35.2% MedAPE. Co-op board approval discounts and unobservable interior finishes create heterogeneity that no tabular dataset can capture."

**Arabic:**
> "لوحة التحليلات تُظهر أداء النموذج مقسّماً حسب منطقة نيويورك وشريحة السعر."

> "لاحظوا مفارقة ستاتن آيلاند: أقل R² في البيانات لكن أفضل MedAPE. السبب: تشابه العقارات يُصغّر التباين الكلي، فيُعاقب R² حتى التنبؤات الدقيقة."

---

### Step 5: Q&A Talking Points (1 minute)

Use this minute as a buffer. If the committee has not started asking questions, summarise:

**English closing:**
> "To summarise: THAMAN is a production-deployed AVM across three cities — New York, Riyadh and Jeddah — using a four-model stacking ensemble across 134 and 117 features respectively (124 for Riyadh plots; Jeddah uses 15, trained on single deeds). It achieves competitive accuracy on 27,763 held-out NYC sales and demonstrates cross-market generalisability on Saudi Arabia's data-scarce district-aggregate market. The full system — data pipelines, training code, API, and web interface — is deployed on Hugging Face and open-sourced on GitHub. Thank you."

**Arabic closing:**
> "خلاصة القول: ثمان نظام تقييم عقاري منتشر فعلياً لثلاث مدن (نيويورك والرياض وجدة)، يستخدم مجموعة من أربعة نماذج ذكاء اصطناعي عبر 134 ميزة في نيويورك، و117 ميزة في الرياض (124 للأراضي)، و15 ميزة في جدة. يحقق دقة تنافسية على 27,763 مبيعة اختبارية في نيويورك، ويُثبت قابلية التعميم على السوق السعودية ذات البيانات المحدودة. النظام كاملاً — البيانات، الكود، الـ API، والواجهة — منشور على Hugging Face ومفتوح المصدر على GitHub. شكراً."

---

## Fallback (if Hugging Face is slow)

If the HF Space is still cold-starting (spinning/loading > 30 sec):

1. **Say:** "The deployed version is loading from cold start — this is common with Hugging Face Spaces after inactivity. While it loads, I'll walk through the architecture." 
2. Switch to showing the paper / slides (if available) and explain the model architecture verbally (§5 of the paper).
3. Keep refreshing the HF tab in the background — it typically loads in 45–90 seconds.
4. **If HF is completely unavailable:** Start the local API — open Terminal and run:
   ```
   cd /Users/totam/Desktop/THAMAN/thaman-app && uvicorn api.main:app --port 8000
   ```
   Then open: `http://localhost:8000/ui` in the browser.
   The local version is identical to the deployed version.
5. **API startup time:** ~30 seconds (spatial KD-tree indexes loading). Say: "The local API is starting up — it needs about 30 seconds to load the spatial indexes into memory."

---

## Key Numbers to Memorize

Print this section and keep it in your pocket.

| Metric | Value | Context |
|--------|-------|---------|
| NYC training rows | 157,329 | Of 185,092 sales 2022–2026 (newest 27,763 held out) |
| NYC features | 134 | Structural + spatial + QoL |
| NYC holdout rows | 27,763 | Time-based, newest 15% |
| NYC R² (holdout) | 0.6495 | Stack v22 |
| NYC MedAPE (holdout) | 20.32% | Stack v22 |
| Riyadh training cells | 7,303 | District-type-quarter, 2018–2025 (open data only) |
| Riyadh features | 117 (plots 124) | Transit, QoL, macro, district price history |
| Riyadh OOF R² | 0.92 (leaky) | In-fold, hybrid: 0.61 known price history / 0.36 none |
| Riyadh OOF MedAPE | 8.40% (leaky) | In-fold, hybrid: 17.4% known price history / 31.2% none |
| Riyadh holdout R² | 0.7858 | 215 cells, 2026 Q1–Q2 (v18 0.7752) |
| Riyadh holdout MedAPE | 14.94% | Per cell (v18 15.61%) |
| Riyadh single deeds MedAPE | 24.27% | Per property, 3,083 MOJ deeds 2026 Q1–Q2 (v18 25.08%) |
| Riyadh holdout MAE | 1,033 SAR/sqm | Per cell |
| Riyadh deed MedAPE interval | 21.6–27.5% | 95%, district-cluster bootstrap (3-seed mean 24.35%) |
| Jeddah training deeds | 89,823 | Single MOJ deeds 2021–2026 Q3, 15 features |
| Jeddah MedAPE | 15.09% | 7,594 deeds 2026 Q2–Q3, 6 seeds, every deed (apartments 13.47, plots 18.11) |
| Jeddah baseline | 16.14% | District × type median of the last 4 quarters |
| Jeddah interval | 14.2–16.4% | 95%, district-cluster bootstrap |
| NYC NTA groups | 212 | Neighbourhood spatial units |
| Riyadh district polygons | 133 | From OSM admin_level=10 |
| Base learners | 4 | XGB-A, XGB-B, LGB, CatBoost |
| Meta-learner | Ridge (L2) | positive=True, alpha=1.0 |
| NYC CV strategy | 10-fold Spatial GroupKFold | Groups = NTA code |
| Riyadh CV strategy | 5-fold Spatial GroupKFold | Groups = district_ar |
| API latency | 200–400 ms local · ~0.7–1.2 s live | Incl. SHAP; live adds free-tier CPU + network |
| Automated tests | 243 | api, scorer, parity, SHAP, regression pins, golden, distribution, load, Jeddah |

---

## Anticipated Committee Questions + Model Answers

---

**Q1: "Why is the Riyadh OOF score higher than the holdout — 0.92 vs 0.79? Isn't that overfitting?"**

> **Short answer:** It's not classical overfitting — mainly a leak in the OOF itself (the district price encodings were computed on all training rows, so each held-out district carried its own price), plus temporal distribution shift. Computed inside the folds, the OOF is R² 0.61 / MedAPE 17.4% for the served hybrid for a district whose earlier prices are known, and 31.2% for a district with no price history.

> **Long answer:** Three factors explain the gap. First, the holdout covers 2026 Q1–Q2 — unseen quarters, not a random sample from the same time period — and its cells are medians of few MOJ deeds (median 8.5, against 20 in training), so they are noisier. Second, when data is organised as district-quarter aggregates, the OOF folds share temporal overlap: the same quarter appears across multiple folds, so the meta-learner sees some temporal information during CV. Third, the dataset has only 7,303 training cells across 163 districts, giving sparse per-district coverage in some areas. These factors combine to inflate OOF relative to the true out-of-time holdout; the largest one, found in December 2026 (L-43), is that the district target encodings were computed on all training rows, so each held-out district carried its own price mean. The leaky OOF MedAPE is 8.4% vs a holdout MedAPE of 14.9% per district cell (v18 alone 15.6%). The honest numbers are the holdout (R² 0.79 per cell) and, for one property, 24.3% on 3,083 individual 2026 deeds (95% interval by district 21.6–27.5%).

---

**Q2: "Why use Ridge as the meta-learner instead of another gradient boosted model?"**

> **Short answer:** LightGBM at the meta level overfits to OOF noise. Ridge prevents this and gives better holdout performance despite a lower OOF score.

> **Long answer:** We empirically tested both. LightGBM meta achieved OOF R²=0.6376 but holdout R²=0.6349. Ridge meta achieved OOF R²=0.5995 but holdout R²=0.6495. The LightGBM meta learned to exploit residual noise and correlation patterns in OOF predictions rather than the true signal — meta-level overfitting. By the time predictions reach the meta-stage, the four base models have already exhausted the non-linear relationships in 134 features. The remaining variance is largely noise, and Ridge's L2 regularisation — with positive=True to enforce blending, not arbitrage — produces conservative, stable weights. This is a concrete, empirically validated architectural decision in the paper.

---

**Q3: "How does THAMAN handle neighbourhoods it has never seen before?"**

> **Short answer:** Fallback encodings — unknown NTAs receive the global median; unknown building classes get the borough mean. The SPARSE_MARKET flag fires if fewer than 5 comparables exist within 800m.

> **Long answer:** Target encodings for NTA, building class, NTA×building class, and borough×building class are computed on training data. At inference, if the queried location maps to an NTA not in the training set, the encoder returns the global mean log-price as a fallback. The SPARSE_MARKET quality flag signals this case to the user. Spatial features (distances, densities) are always computable from the KD-tree indexes regardless of NTA coverage.

---

**Q4: "What would it take to improve the Riyadh model accuracy?"**

> **Short answer:** Typed individual deeds with property attributes, open data after 2026 Q2, and open property attributes (floor, unit size, age).

> **Long answer:** Three improvements would have the most impact. First, typed individual transactions: the open MOJ deeds are individual but carry no property type or attributes, so training uses 7,303 district cells; typed parcel-level records could expand that to hundreds of thousands of rows. Second, open data after 2026 Q2: MOJ deeds moved to the Real Estate Registry, so district prices (and the plots model's time-adjusted price) are frozen at 2026 Q2. Third, open property attributes (floor, interior size, age) would add the structural quality signal that district cells lack. (Listing platforms such as SA_Aqar were dropped for licensing.)

> **If pressed on the plots segment specifically:** We did the error analysis. Plot MedAPE of 20.8% is systematic underprediction — median signed error of −15%, reaching −20% in 2025 Q1 — because plot prices surged in 2025 faster than the lagged district features could track, especially in illiquid districts (3–5 deeds a quarter: 33% MedAPE). We empirically tested citywide per-type lag and momentum features; they did not improve the plot segment. The served hybrid now prices plots with a dedicated model that adds a time-adjusted district price: over 3 seeds plot error fell from 16.0% to 14.3% on holdout cells and from 22.1% to 20.6% on individual 2026 deeds without price outliers; counting every deed (as served) plots read 24.6% → 22.7%.

---

**Q5: "Why did you use a time-based split instead of random split for evaluation?"**

> **Short answer:** Random splitting causes temporal leakage — the model would learn from 2025 sales while predicting 2024 sales, giving a falsely optimistic score.

> **Long answer:** Real estate prices are temporally correlated — a sale in Brooklyn in January 2025 is highly informative about a sale in the same neighbourhood in February 2025. A random split would put some 2025 sales in training and some 2024 sales in test, allowing the model to effectively "look into the future." The time-based split — oldest 85% for training, newest 15% for holdout — simulates the real-world deployment scenario: the model is trained on historical data and asked to price properties it has never seen in a subsequent time period.

---

**Q6: "What is the difference between MedAPE and MAPE, and why do you prefer MedAPE?"**

> **Short answer:** MAPE averages percentage errors; MedAPE takes the median. One Manhattan $10M misvaluation can swing MAPE by several percentage points while barely moving MedAPE.

> **Long answer:** MAPE = mean(|y_true − y_pred| / y_true). In a right-skewed price distribution, a single extreme misvaluation — e.g. a $10M Manhattan penthouse predicted at $6M — contributes 40% / n to the MAPE, dominating the metric. MedAPE takes the 50th percentile of the absolute percentage error distribution, making it robust to such outliers. MedAPE is also the standard reporting metric in AVM industry literature (IAAO standards, Fannie Mae AVM guidelines). For a user-facing system, MedAPE answers: "what error does a typical user experience?" — which is the meaningful question.

---

**Q7: "Is your model fair? Does it discriminate by neighbourhood demographics?"**

> **Short answer:** Fairness is a known concern for AVMs. We include median income and crime rate as features — these reflect market reality but can encode historical inequity.

> **Long answer:** This is a legitimate and important question. The model uses median_income_nta and crime_rate_nta as features, which are themselves products of historical patterns including redlining and unequal resource allocation. A model trained on market prices will learn these patterns — because the market itself encodes them. Literature shows commercial AVMs have produced systematically higher errors in majority-Black neighbourhoods (Phan, 2018; broader AVM bias research). A fairness audit — measuring error rates stratified by NTA demographic composition — is listed as future work. The academic contribution here is not claiming the model is unbiased, but making its inputs transparent via SHAP so users can see exactly which features are driving any given estimate.

---
