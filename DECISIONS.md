# THAMAN UI v2 — decisions log

Every assumption or deviation from `THAMAN_Unified_UI_Prompt.md` (v2). Newest last.
Owner approved "your call" on Phase-1 questions 1–7 (2026-12-09).

| # | Topic | Decision | Why |
|---|---|---|---|
| D1 | Basemap | OpenStreetMap standard tiles; dark theme = CSS filter on the tile pane. Not CARTO. | CARTO basemaps started requiring an API key (served "API KEY REQUIRED" tiles, blanked the live map). Revisit if a CARTO key is added as a Space secret. |
| D2 | Bedrooms / bathrooms | Not in the form. | Neither model uses them (rule 5: existing code wins on model behaviour); a field that cannot move the price would mislead users. |
| D3 | API routes | New `/api/{city}/predict` and `/api/{city}/meta` alongside the existing `/predict`, `/predict/riyadh`. | Old routes are used by tests, the health-check routine, README and embeds. |
| D4 | Backend changes beyond adapters | Kept two bug fixes made before v2: Riyadh English property types now map to the Arabic categories the model was trained on; NYC SHAP weight lookup no longer falls back to LightGBM's coefficient for v22. Removed the currency `contribution` field (trap 1). | Both were correctness bugs; neither changes model weights or prediction math for valid Arabic input. |
| D5 | Binary assets | Self-hosted fonts (WOFF2), PNG icons and og-image ship via the `Turki-Almurahhem/thaman-models` hub repo + `download_models.py`. | The Space git remote rejects binary files. |
| D6 | Analytics page | In scope for leaks/tokens; its model-history content is served by the backend so no city facts live in frontend code. | DoD leak grep runs over all of `frontend/`. |
| D7 | Identity proof | Regions that legitimately differ by city carry `data-variable` and are masked: prices/values, map tiles, property-type chip list, city-specific form fields, city-only cards. | Spec allows "which feature rows exist" to differ; their pixels cannot match. |
| D8 | Line heights | Spec gives one `--th-lh` (1.5 / ar 1.75); headings use derived `--th-lh-tight` 1.25 / ar 1.5. | Display/h1 at 1.5 looked loose. |
| D9 | Overlay colours | Literals the spec names in component rules (focus ring, switcher track, backdrop, map borders, white marker outline, top-bar hovers, shimmer, pin shadow) are tokens in block 2 of tokens.css. | Rule 2: visual values only from tokens.css. |
| D10 | Layout | Top bar 56px below 1024px (spec only says 56 on mobile, 64 ≥1024). | Tablet range unspecified. |
| D11 | Map z-index | Map controls 400, coverage mask pane 350, both inside isolated `.th-map`. | Trap 5. |
| D12 | Fonts | Self-hosted Plex WOFF2 subsets, 136 KB total; Arabic 500 served by the 400 file (`font-weight: 400 500`). | Full 4-weight Arabic put the set at 169 KB, over the 150 KB budget. |
| D13 | Riyal sign | U+20C1 drawn from "Saudi Riyal Font" © Emran Alhaddad, SIL OFL 1.1, inline SVG; logo bars keep rx .5 (radius 2 exceeds the 2-unit bar width). | Spec §4.2; Plex has no glyph. |
| D14 | Dark city switcher | Selected segment is a light pill with dark text in dark mode. | Spec's surface-on-topbar pill is ~1.1:1 against the dark bar (fails 3:1 UI contrast). |
| D15 | Danger hover | `filter: brightness(.92)`. | Spec gives no danger hover value. |
| D16 | Dark primary hover / danger label | `--th-primary-500:#A9CBEE`, `--th-on-neg:#0B1220` in dark. | Spec values failed AA in dark (2.05:1, 3.21:1). |
| D17 | Model feature names | `features.js` keys are the models' feature identifiers (e.g. `riyadh_connectivity_score`); they stay verbatim even though the DoD leak grep matches them. | Renaming would break the API contract; they are identifiers, not city facts. |
| D18 | Nearby `group` | Not sent by the backend; the frontend takes each feature's group from `features.js`. | One source of truth for grouping. |
| D19 | Leaflet controls in RTL | Custom map controls positioned with logical properties (`inset-inline-end`), so no Leaflet `position` switching is needed. | Spec §3 Map concern is handled by not using Leaflet's own controls. |
| D20 | Coverage outline | City boundary file moved out of `frontend/` to `data/processed/coverage_outline_nyc.geojson`, served by `GET /api/{city}/outline`. | Leak rule: no city data inside `frontend/`. |
| D21 | Riyadh v13 adoption | New Riyadh model is promoted only if it beats the live model on the *identical* holdout rows (2025 Q1 → 2026 Q4). v13a: R² 0.8142 / MedAPE 14.01% vs v12 0.7875 / 15.90%. v13b (+30 district features) no better → not adopted (would need 28 new inference inputs). | Fair comparison; thesis keeps both numbers (v12 on its own holdout 0.8014). |
