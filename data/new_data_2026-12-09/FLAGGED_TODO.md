# Flagged data — please download (2026-12-09)

Save every file into this folder (`data/new_data_2026-12-09/`), in `nyc/` or `riyadh/`.
Tell Claude when done; it will check and load them.

---

## 1. US Census API key  ⭐ most useful
- **Link:** https://api.census.gov/data/key_signup.html
- **Do:** fill in organisation (e.g. "Umm Al-Qura University") + email → key arrives by email in a minute → click the activation link in the email.
- **Then:** paste the key to Claude. Claude pulls NYC income + population, ACS 2024 (ours is 2020).
- **Save:** nothing to save.

## 2. ~~GASTAT Real Estate Price Index~~ ✅ DONE (user downloaded 2025 Q1→2026 Q3 Excel; saved as `riyadh/gastat_rei/REPI_YYYY_Qn.xlsx`)
- **Link:** https://www.stats.gov.sa/en/statistics-tabs?tab=436312&category=417706
  (or stats.gov.sa → Statistics → Economic → Real Estate Price Index)
- ✅ Claude got 2023 Q4 → 2025 Q3 from open.data.gov.sa. **Still needed: 2025 Q4, 2026 Q1, Q2, Q3 only.**
- **Do:** download the **Excel tables** (not the PDF) for **2025 Q4 → 2026 Q3**. Want: index by sector (residential / commercial / agricultural), by property type, and by region (Riyadh).
- **Save:** `riyadh/` (keep the original file names).
- Already have: Q3 2026 summary PDF only.

## 3. ~~Saudi Open Data — MOJ real estate transactions~~ ✅ DONE by Claude (all 27 quarters 2020→2026 Q3) — skip
- **Link:** https://open.data.gov.sa/ → search "الصفقات العقارية" or "real estate transactions" (publisher: وزارة العدل Ministry of Justice)
- **Do:** download only **2026 Q2 and 2026 Q3** if they exist (2020 → 2026 Q1 already collected from the GitHub copy).
- **Save:** `riyadh/`
- Priority: low.

## 4. Bayut asking prices — Riyadh
- **Link:** https://www.bayut.sa/en/riyadh/properties-for-sale/
- **Do:** only if you have the method you used in May 2026 (the old file is `data/processed/bayut_listings_riyadh.json`). Otherwise **skip** — Haraj listings are being refreshed already.
- **Save:** `riyadh/bayut_listings_riyadh_YYYYMMDD.json`
- Priority: low.

## 5. Riyadh metro / bus network — newer version
- **Link:** https://data.rcrc.gov.sa/ (Royal Commission for Riyadh City open data) — or wherever the 2024 file `metro-stations-in-riyadh-by-metro-line-and-station-type-2024.geojson` came from.
- **Do:** download a **2025 or 2026** version of metro stations / metro lines / bus stops, **only if one exists**.
- **Save:** `riyadh/`
- Priority: low.

---

| # | Item | Priority | Status |
|---|---|---|---|
| 1 | Census API key | high | ☐ |
| 2 | GASTAT price index tables | — | ✅ done |
| 3 | MOJ 2026 Q2–Q3 | — | ✅ done |
| 4 | Bayut | low (skip ok) | ☐ |
| 5 | Metro/bus update | low (skip ok) | ☐ |
