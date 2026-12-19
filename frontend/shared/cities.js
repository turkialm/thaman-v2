// The only frontend file allowed to name a city (spec v2 §4.1).
// Everything else about a city (property types, fields, examples, map layers,
// model stats) comes from GET {api}/meta.
export const CITIES = {
  nyc:    { name: { en: "New York City", ar: "نيويورك" }, switch: "New York · نيويورك", center: [40.7128, -74.0060], zoom: 11,
            bounds: [[40.47, -74.27], [40.93, -73.68]], currency: "USD", unit: "sqft", api: "/api/nyc" },
  riyadh: { name: { en: "Riyadh", ar: "الرياض" }, switch: "Riyadh · الرياض", center: [24.7136, 46.6753], zoom: 11,
            bounds: [[24.35, 46.35], [25.15, 47.10]], currency: "SAR", unit: "m2", api: "/api/riyadh",
            legacyTypes: { "شقة": "apartment", "فيلا": "villa", "قطعة أرض-سكنى": "residential_plot", "عمارة": "building" } },  // old ?rtype= share links
  jeddah: { name: { en: "Jeddah", ar: "جدة" }, switch: "Jeddah · جدة", center: [21.5433, 39.1728], zoom: 11,
            bounds: [[21.20, 38.95], [22.02, 39.42]], currency: "SAR", unit: "m2", api: "/api/jeddah" },
};
for (const [id, c] of Object.entries(CITIES)) c.id = id;
export const DEFAULT_CITY = "nyc";
export const cityIds = Object.keys(CITIES);
export const getCity = (id) => CITIES[id] || CITIES[DEFAULT_CITY];
