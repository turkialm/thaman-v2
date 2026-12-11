# Leaflet 1.9.4 (self-hosted)

Verbatim copies of `https://unpkg.com/leaflet@1.9.4/dist/leaflet.{js,css}`, BSD-2-Clause,
© 2010–2023 Vladimir Agafonkin, © 2010–2011 CloudMade (notice kept in the JS header).

- `leaflet-1.9.4.js`: byte-identical, sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo= (Leaflet's published SRI).
- `leaflet-1.9.4.css`: published file (sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY=) with its
  three `url(images/...)` made absolute to unpkg (default marker / layers-control images, which THAMAN
  does not use; the repo cannot hold binaries). Served inside `/ui/app.bundle.css`.

Why: the CDN stylesheet was the last render-blocking request on mobile (a separate DNS + TLS
connection, ~1.1 s on Lighthouse's slow-4G profile). tests/test_ledger_guards.py checks the JS hash.
