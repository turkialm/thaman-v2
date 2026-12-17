# Research scan — tools, libraries, papers (Jun → Dec 2026)

Searched 2026-12-09. Ranked by value to THAMAN, with effort and risk.
Dates come from the sources; a few arXiv dates looked inconsistent, so those are flagged.
Nothing here is adopted yet. Each item that touches the model should go through the
v13 candidate harness (`training/archive/train_stack_riyadh_v13.py`, same holdout, `comparison.json`).

## Do next (high value, low risk)

| # | What | Why it fits THAMAN | Effort |
|---|---|---|---|
| 1 | **Conformal prediction intervals**, spatially weighted (Hjort et al., arXiv 2312.06531; Bastos & Paquette, *J. Property Research* 2024) via MAPIE | Our `confidence_low/high` are heuristic (`adaptive_confidence`). Conformal intervals give a *measured* coverage claim ("90% promised, X% observed on the 2025–26 holdout"). Spatial weighting fixes neighbourhood-level miscoverage. Strong defense point. | 1–2 days; no model retrain, uses existing OOF/holdout dumps |
| 2 | **Fetch MOJ 2026 Q3** | A third-party listing says the national open-data platform has MOJ deals through 2026 Q3; a community mirror says "MOJ through July 2026". We have up to 2026 Q2. The existing Playwright pipeline handles it. | 1 hour |
| 3 | **Cite in thesis / defense**: spatial-CV study (arXiv 2609.00375; arXiv stamp says Jul 2026), Geerts et al. 2025 benchmark (GNNs do not beat tuned LightGBM/CatBoost on house prices, cited in arXiv 2611.01615), LLM-appraisal study (arXiv 2506.11812: LLMs competitive but below ML, weak on time shift) | Each one backs a design choice we already made: spatial GroupKFold, tree stack instead of a GNN, ML instead of an LLM. Ready-made answers for committee questions. | 1 hour |
| 4 | **Related work, Saudi**: "Predicting Apartment Prices from Arabic Online Listings in Saudi Arabia" (IJACSA Vol 17 No 10, 2026); "Predicting Apartment Rental Prices in Riyadh … LLM-Augmented Arabic Text Features" (ResearchGate) | Closest published work to THAMAN Riyadh; positions our deed-based model against listing-based ones. | 1 hour |

## Worth a candidate experiment

| # | What | Notes |
|---|---|---|
| 5 | **TabPFN-2.5 / 3.x** (tabular foundation models) as a 4th base learner or benchmark for Riyadh | Riyadh training set is 5.8k rows, the regime where foundation models do best (TabArena leaderboard; independent benchmarks). Vendor claim of an 85% regression win rate is against *default* XGBoost, not our tuned stack. Check the model licence before shipping; inference needs more CPU/RAM than trees on the HF Space. |
| 6 | **XGBoost 3.3/3.4**: expectile + revised quantile/MAE objectives, native categoricals on by default | Quantile heads could replace heuristic intervals (alternative to #1). **Risk**: we pin `xgboost<3.2` because the live pickles were saved with 3.1.3; upgrading means retraining both cities and re-pinning tests. |
| 7 | **AlphaEarth Foundations satellite embeddings** (64-d per 10 m pixel, yearly 2017–2025, CC-BY 4.0, on Source Cooperative / GCS) as district land-use features | No published house-price study yet (closest: arXiv 2604.03456, urban signals, income R² 0.44), so a positive result would be a genuine contribution. District averages of embeddings drop straight into the v13 candidate harness. |
| 8 | **LLM-extracted features from listing text** (listing descriptions → structured attributes; arXiv 2611.01615 does this with images too) | Fills the gap we list as a limitation (no condition/finish data). Needs an LLM call per listing at build time, not at inference. |

## Later / watch

- **MapLibre GL JS v6** (shipped mid-2026) + **MapLibre Tile (MLT)** format (Jan 2026) + PMTiles: GPU vector maps would make the 59 pre-baked sales tiles and choropleths faster. Large migration from Leaflet; not before the defense.
- **scikit-learn 1.8**: array-API (GPU) support, free-threaded Python 3.14 wheels. Already on 1.8.0; nothing to change.
- **shapiq** (Shapley *interactions*; latest release found v1.3.1, Jul 2025): could show "district × type" interaction effects in the explainer. Nice-to-have.
- **Temporal graph networks** for cross-city appraisal (MetaTransfer, arXiv 2410.08947 v2, Mar 2026): research-grade; benchmarks above say tuned trees still win.
- **Real Estate Registry (RER) API**: no public spec found as of the scan; MOJ open-data files + REGA indicators remain the official route. Commercial APIs exist (e.g. Aqarsas, built on MOJ and RER data) but would add a paid dependency.

## Sources
- [Residential price modelling with spatially validated ML (arXiv 2609.00375)](https://arxiv.org/html/2609.00375)
- [LLM-enhanced multimodal house price prediction (arXiv 2611.01615)](https://arxiv.org/html/2611.01615)
- [Interpretable mass cadastral valuation models (arXiv 2506.15723)](https://arxiv.org/html/2506.15723v3)
- [Multimodal ML for real estate appraisal — survey (arXiv 2503.22119)](https://arxiv.org/html/2503.22119v1)
- [On the performance of LLMs for real estate appraisal (arXiv 2506.11812)](https://arxiv.org/pdf/2506.11812)
- [Spatially weighted conformal prediction for AVMs (arXiv 2312.06531)](https://arxiv.org/pdf/2312.06531)
- [On the uncertainty of real estate price predictions (J. Property Research)](https://www.tandfonline.com/doi/full/10.1080/09599916.2024.2403998?af=R)
- [TabPFN-2.5 technical report (arXiv 2511.08667)](https://arxiv.org/pdf/2511.08667)
- [The state of tabular foundation models (2026)](https://mindfulmodeler.substack.com/p/the-state-of-tabular-foundation-models)
- [Benchmarking TFMs for conditional density regression (arXiv 2603.26611)](https://arxiv.org/html/2603.26611v1)
- [TabPFN (Wikipedia: v3 May 2026, v3.5 Sep 2026)](https://en.wikipedia.org/wiki/TabPFN)
- [XGBoost 3.3.0 release notes](https://xgboost.readthedocs.io/en/stable/changes/v3.3.0.html) · [3.4.0](https://xgboost.readthedocs.io/en/latest/changes/v3.4.0.html)
- [scikit-learn 1.8 release highlights](https://scikit-learn.org/stable/auto_examples/release_highlights/plot_release_highlights_1_8_0.html)
- [AlphaEarth Foundations embeddings (Source Cooperative)](https://source.coop/tge-labs/aef) · [Earth embeddings reveal urban signals (arXiv 2604.03456)](https://arxiv.org/html/2604.03456v1)
- [Meta-transfer temporal graph networks for cross-city appraisal (arXiv 2410.08947)](https://arxiv.org/html/2410.08947)
- [MapLibre Tile announcement](https://maplibre.org/news/2026-01-23-mlt-release/) · [MapLibre newsletter Jul 2026 (GL JS v6)](https://maplibre.org/news/2026-08-02-maplibre-newsletter-jul-2026/)
- [shapiq (PyPI)](https://pypi.org/project/shapiq)
- [Saudi real estate open-data mirror, release v2026-09-14](https://github.com/civillizard/Saudi-Real-Estate-Data/releases/tag/v2026-09-14) · [MOJ transactions listing (coverage to 2026 Q3)](https://apify.com/othys/saudi-real-estate-transactions-moj)
- [Apartment prices from Arabic listings in Saudi Arabia (IJACSA 2026)](https://thesai.org/Downloads/Volume17No10/Paper_44-Predicting_Apartment_Prices_from_Arabic_Online_Listings_in_Saudi_Arabia.pdf)
- [Riyadh apartment rents with LLM-augmented Arabic text features](https://www.researchgate.net/publication/404298820_Predicting_Apartment_Rental_Prices_in_Riyadh_A_Machine_Learning_Approach_with_LLM-Augmented_Arabic_Text_Features)
