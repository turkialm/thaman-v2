/* THAMAN API adapter (spec §6): one request/response shape for both cities.
   predict(city, input) → { prediction, low, high, confidence, currency, area_unit, area,
     price_per_unit, medape, model, shap: [{ feature, value, contribution, description }],
     base_value, nearby: [{ feature, value }], region, qc, asking, raw }
   The backend endpoints are unchanged; this file maps between them. */
(function (g) {
  "use strict";

  async function request(path, { method = "GET", body, signal } = {}) {
    const res = await fetch(path, {
      method,
      headers: body ? { "Content-Type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
      signal,
    });
    if (!res.ok) {
      let detail = "";
      try { const j = await res.json(); detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch (_) {}
      const err = new Error(detail || `HTTP ${res.status}`);
      err.status = res.status;
      throw err;
    }
    return res.json();
  }

  /* Confidence from the width of the prediction interval (spec §4.5) */
  function confidenceFromInterval(pred, low, high) {
    const half = (high - low) / 2 / Math.max(pred, 1);
    return half <= 0.15 ? "high" : half <= 0.25 ? "medium" : "low";
  }

  /* input = { lat, lon, type, values: { [fieldId]: value } } — built by the form */
  function buildPayload(city, input) {
    const body = { latitude: input.lat, longitude: input.lon };
    const fields = [...city.fields, ...city.moreFields];
    for (const f of fields) {
      const v = input.values[f.id];
      if (v === "" || v == null || (typeof v === "number" && !isFinite(v))) continue;
      if (f.kind === "bldgclass") continue;           // handled below
      body[f.api] = f.int ? Math.round(+v) : (f.kind === "select" ? +v : +v);
    }
    const type = city.propertyTypes.find((t) => t.id === input.type);
    if (city.id === "nyc") {
      body.bldgclass = (input.values.bldgclass || type?.id || "").toUpperCase();
      body.borough = input.region;
      if (body.prior_sale_price != null) body.has_prior_sale = 1;
    } else {
      body.property_type = type?.api;
    }
    return body;
  }

  function normalize(city, raw, input) {
    const isNyc = city.id === "nyc";
    const prediction = isNyc ? raw.predicted_price : raw.predicted_total_sar;
    const low = isNyc ? raw.confidence_low : raw.confidence_low_sar;
    const high = isNyc ? raw.confidence_high : raw.confidence_high_sar;
    const area = isNyc ? input.values.area : raw.area_sqm;
    const pricePerUnit = isNyc ? raw.price_per_sqft : raw.predicted_price_sqm;
    return {
      prediction, low, high,
      confidence: confidenceFromInterval(prediction, low, high),
      currency: city.currency,
      area_unit: city.areaUnit,
      area: +area,
      price_per_unit: pricePerUnit,
      medape: raw.medape_pct,
      model: raw.model,
      base_value: raw.shap_base_value,
      shap: (raw.top_drivers || [])
        .filter((d) => d.contribution != null)
        .map((d) => ({ feature: d.feature, value: d.value, contribution: d.contribution, description: d.description })),
      nearby: Object.entries(raw.spatial_features || {}).map(([feature, value]) => ({ feature, value })),
      region: isNyc ? raw.borough_name : raw.district_ar,
      qc: raw.avm_qc || null,
      asking: raw.asking_price_total != null ? {
        total: raw.asking_price_total, perUnit: raw.asking_price_psqm,
        spread: raw.asking_spread_pct, source: raw.asking_price_source,
      } : null,
      raw,
    };
  }

  async function predict(city, input, { signal } = {}) {
    const raw = await request(city.api.predict, { method: "POST", body: buildPayload(city, input), signal });
    return normalize(city, raw, input);
  }

  /* Address search via Nominatim, biased to the city (≤6 results) */
  async function geocode(city, q, lang) {
    const gc = city.geocoder;
    const url = "https://nominatim.openstreetmap.org/search?" + new URLSearchParams({
      q: q + gc.suffix, format: "json", limit: "6", addressdetails: "1",
      countrycodes: gc.countrycodes, bounded: "1", viewbox: gc.viewbox,
    });
    const res = await fetch(url, { headers: { "Accept-Language": lang === "ar" ? "ar,en" : "en" } });
    const rows = await res.json();
    return rows.map((r) => {
      const a = r.address || {};
      const primary = [a.house_number, a.road].filter(Boolean).join(" ") || r.name || r.display_name.split(",")[0];
      const secondary = [a.neighbourhood || a.suburb || a.quarter, a.city_district || a.borough || a.city]
        .filter(Boolean).join(" · ");
      return { primary, secondary, lat: +r.lat, lon: +r.lon };
    });
  }

  g.THApi = { request, predict, geocode, buildPayload, normalize, confidenceFromInterval };
})(window);
