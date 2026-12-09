# THAMAN — UI migration changelog

## v2 unified UI (spec `THAMAN_Unified_UI_Prompt.md` v2) — 2026-12-09

One frontend, one identity, two cities. Assumptions and deviations: `DECISIONS.md` (D1–D20).

### Size
| | Before | After |
|---|---|---|
| Main app (HTML + JS + CSS) | 6,792 lines (`index.html` 1,071 · `app.js` 3,289 · `style.css` 2,432) | 3,303 lines across shared modules |
| Largest app file | 3,289 lines | 206 (`app/main.js`) |
| Own JS (gzipped, excl. Leaflet) | — | 35.6 KB (budget 60 KB) |
| Fonts | Google Fonts (Inter + Tajawal) | self-hosted IBM Plex WOFF2, 136 KB (budget 150 KB) |

### Phases
1. **Audit** — inventory, differences, hard-coded city values, API shapes, target transform (log1p), SHAP source (CatBoost base learner × stack weight).
2. **Identity & tokens** — `frontend/shared/tokens.css` (spec verbatim + logged derived block), logo/mark/mono/favicon/app icons/og-image, self-hosted Plex, Saudi riyal sign U+20C1 as inline SVG.
3. **Components** — ES modules in `frontend/shared/ui/` (dom, format, i18n, icons, logo, controls, result, shap, nearby, feedback, search, topbar, page); `styleguide.html` shows every state × light/dark × EN/AR.
4. **City config, i18n, API** — `cities.js` reduced to the spec shape; `GET /api/{city}/meta` (property types validated against trained categories) and `POST /api/{city}/predict` (one response shape, `target: "log"`, log-space SHAP); all labels in `i18n/{en,ar}.json`.
5. **Wire up, delete** — `index.html` → `app/main.js` (api, map, layers, form, results, report); landing, batch (now bilingual), embed, 404, analytics chrome on shared modules; deleted `app.js`, `style.css`, `components.js`, `pagechrome.js`, global `api/icons/i18n/logo/cities` scripts.

### Logic traps handled
SHAP shown as % (`expm1`) for the log target · CatBoost-scope tooltip · confidence from interval width (< .25 / < .50) · count-up `aria-hidden` + one `aria-live` announcement · Leaflet isolated under the chrome · abort/ignore stale requests on city, language and location change · out-of-coverage clicks never call the API · "typical error" labelled as a model property.

### Backend fixes found during the migration
- Riyadh English property types were ignored by the model (all type flags 0); now mapped to the Arabic categories. Riyadh regression pins re-pinned.
- NYC SHAP weight lookup used LightGBM's coefficient for v22.
- `/riyadh/stats` reported an old model's metrics; now read from `riyadh_meta.json`.

### Checks
`pytest` 117 pass · contrast script 0 failures (both themes) · i18n key parity + feature-label coverage tests · identity proof (`scripts/ui_checks/identity_proof.py`) 0 differing components over 8 combinations · Lighthouse accessibility 100 (NYC EN light, Riyadh AR dark).

### Known gap
`frontend/charts.html` (Analytics, 2,299 lines) keeps its own model-history content, which names the cities; it uses the shared chrome and tokens but is not yet split into modules or fed from the backend.
