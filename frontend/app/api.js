// Data layer: city meta, unified predict, address search. Trap 6 — every call that
// a newer one supersedes is aborted, and late responses are ignored.

const metaCache = new Map();

export async function request(path, { method = "GET", body, signal } = {}) {
  const res = await fetch(path, { method, signal, body: body ? JSON.stringify(body) : undefined,
    headers: body ? { "Content-Type": "application/json" } : undefined });
  if (!res.ok) {
    const err = new Error(`HTTP ${res.status}`);
    err.status = res.status;
    throw err;
  }
  return res.json();
}

/** GET {api}/meta, cached per city. */
export function getMeta(city) {
  if (!metaCache.has(city.api)) metaCache.set(city.api, request(`${city.api}/meta`));
  return metaCache.get(city.api);
}

/** One controller per "channel": starting a new call aborts the previous one. */
export function latest() {
  let ctrl = null, seq = 0;
  return {
    async run(fn) {
      ctrl?.abort();
      ctrl = new AbortController();
      const mine = ++seq;
      const out = await fn(ctrl.signal);
      if (mine !== seq) throw Object.assign(new Error("stale"), { name: "AbortError" });
      return out;
    },
    abort() { ctrl?.abort(); seq++; },
  };
}

/** POST {api}/predict. input = { lat, lon, type, region, values }. */
/** explain=false: price first; the NYC explanation is computed in the background and comes with the next call. */
export function predict(city, input, signal, { explain = true } = {}) {
  return request(`${city.api}/predict${explain ? "" : "?explain=false"}`, { method: "POST", signal, body: {
    latitude: input.lat, longitude: input.lon, property_type: input.type,
    region: input.region == null ? null : String(input.region), values: input.values } });
}

/** Nominatim search bounded to the city (≤ 6 results). */
export async function geocode(meta, q, lang) {
  const g = meta.geocoder;
  const url = "https://nominatim.openstreetmap.org/search?" + new URLSearchParams({
    q: q + g.suffix, format: "json", limit: "6", addressdetails: "1", countrycodes: g.countrycodes, bounded: "1", viewbox: g.viewbox });
  const rows = await (await fetch(url, { headers: { "Accept-Language": lang === "ar" ? "ar,en" : "en" } })).json();
  return rows.map((r) => {
    const a = r.address || {};
    const primary = [a.house_number, a.road].filter(Boolean).join(" ") || r.name || r.display_name.split(",")[0];
    const secondary = [a.neighbourhood || a.suburb || a.quarter, a.city_district || a.borough || a.city].filter(Boolean).join(" · ");
    return { primary, secondary, lat: +r.lat, lon: +r.lon };
  });
}
