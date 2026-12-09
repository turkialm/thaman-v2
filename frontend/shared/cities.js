/* THAMAN city configuration (spec §6).
   The ONLY frontend file that may contain a city name, coordinate, currency, unit,
   endpoint or city-specific option. Everything else reads from CITIES. */
(function (g) {
  "use strict";

  const CITIES = {
    nyc: {
      id: "nyc",
      name: { en: "New York City", ar: "نيويورك" },
      switchLabel: "New York · نيويورك",
      center: [40.7128, -74.0060],
      zoom: 11, minZoom: 9, maxZoom: 18,
      maxBounds: [[40.40, -74.40], [41.00, -73.60]],
      // Coverage check: point-in-polygon against the NTA layer (borough comes from
      // the polygon's borocode). bbox is the fallback while that layer loads.
      coverage: { bbox: [[40.47, -74.27], [40.93, -73.68]], polygons: "/layers/nta", regionProp: "borocode",
                  outline: "/ui/nyc_boundary.geojson" },   // dissolved city boundary → red mask outside
      currency: "USD",
      currencyLabel: { en: "$", ar: "$" },
      zipLabel: { en: "ZIP {zip}", ar: "الرمز البريدي {zip}" },
      areaUnit: "sqft",
      areaUnitLabel: { en: "sq ft", ar: "قدم²" },
      model: { name: "Stack v22", medape: 20.32, r2: 0.6495, features: 134 },
      api: {
        predict: "/predict",
        layers: { choropleth: "/layers/nta", heatmap: "/layers/nyc-heatmap", sales: "/sales/tile" },
        salesGrid: { tile: 0.05, minLat: 40.45, minLon: -74.30 },   // must match the server's tile grid
        comps: "/market/comps",
        nearbySales: "/nearby",
        bldgclasses: "/bldgclasses",
      },
      batch: {
        endpoint: "/batch",
        required: ["latitude", "longitude", "gross_square_feet", "building_age", "bldgclass", "borough", "numfloors", "residential_units"],
        optional: ["land_square_feet", "has_elevator", "is_condo", "is_multifamily", "is_single_fam", "builtfar", "residfar",
                   "prior_sale_price", "has_prior_sale", "is_flip", "renovated_since_2018"],
        text: ["bldgclass"],
        int: ["building_age", "borough", "residential_units"],
        regionColumn: "borough",
        example: [
          [40.7580, -73.9855, 1200, 45, "R4", 1, 12, 1],
          [40.6782, -73.9442, 900, 70, "A1", 3, 2, 1],
          [40.7282, -73.7949, 2400, 30, "D4", 4, 6, 4],
          [40.8448, -73.8648, 1800, 55, "B1", 2, 3, 2],
          [40.5795, -74.1502, 1600, 85, "A2", 5, 2, 1],
        ],
      },
      geocoder: { suffix: ", New York City", countrycodes: "us", viewbox: "-74.26,40.47,-73.70,40.92" },
      regions: {   // borough codes → names (API needs the code)
        1: { en: "Manhattan", ar: "مانهاتن" }, 2: { en: "Bronx", ar: "برونكس" },
        3: { en: "Brooklyn", ar: "بروكلين" }, 4: { en: "Queens", ar: "كوينز" },
        5: { en: "Staten Island", ar: "ستاتن آيلاند" },
      },
      propertyTypes: [
        { id: "A1", icon: "house",      label: { en: "Single-family",   ar: "منزل مستقل" },          defaults: { floors: 2, units: 1 } },
        { id: "A5", icon: "house",      label: { en: "Row house",       ar: "منزل متصل" },            defaults: { floors: 3, units: 1 } },
        { id: "B2", icon: "house",      label: { en: "Two-family",      ar: "منزل لعائلتين" },        defaults: { floors: 2, units: 2 } },
        { id: "C0", icon: "building",   label: { en: "3-unit walk-up",  ar: "مبنى 3 وحدات" },         defaults: { floors: 3, units: 3 } },
        { id: "C1", icon: "building",   label: { en: "Walk-up 4–6",     ar: "مبنى 4–6 وحدات" },       defaults: { floors: 4, units: 5 } },
        { id: "R1", icon: "building-2", label: { en: "Condo (walk-up)", ar: "شقة تمليك بلا مصعد" },   defaults: { floors: 4, units: 1 } },
        { id: "D4", icon: "building-2", label: { en: "Elevator condo",  ar: "شقة تمليك بمصعد" },      defaults: { floors: 12, units: 1 } },
        { id: "C6", icon: "building-2", label: { en: "Co-op",           ar: "شقة تعاونية" },          defaults: { floors: 6, units: 1 } },
        { id: "S1", icon: "store",      label: { en: "Mixed-use",       ar: "سكني تجاري" },           defaults: { floors: 2, units: 1 } },
      ],
      // Form fields in spec order (§4.3). Only inputs the model uses.
      fields: [
        { id: "area",  api: "gross_square_feet", kind: "number", unitKey: "area", min: 100, max: 500000, required: true, placeholder: 1800 },
        { id: "age",   api: "building_age",      kind: "number", unitKey: "years", min: 0, max: 200, required: true, placeholder: 55, int: true },
        { id: "floors", api: "numfloors",        kind: "stepper", min: 1, max: 120, required: true, value: 2 },
        { id: "units", api: "residential_units", kind: "stepper", min: 0, max: 2000, required: true, value: 1 },
      ],
      moreFields: [
        { id: "bldgclass", api: "bldgclass", kind: "bldgclass" },
        { id: "land",      api: "land_square_feet", kind: "number", unitKey: "area", min: 0, max: 2000000,
          label: { en: "Land area", ar: "مساحة الأرض" } },
        { id: "renovated", api: "renovated_since_2018", kind: "select",
          label: { en: "Renovated since 2018", ar: "رُمِّم منذ 2018" },
          options: [{ v: "", en: "Unknown", ar: "غير معروف" }, { v: 1, en: "Yes", ar: "نعم" }, { v: 0, en: "No", ar: "لا" }] },
        { id: "prior",     api: "prior_sale_price", kind: "number", unitKey: "currency", min: 0, max: 500000000,
          label: { en: "Last sale price", ar: "سعر آخر بيع" } },
      ],
      exampleAddresses: [
        { label: { en: "Bed-Stuy, Brooklyn", ar: "بيد-ستاي، بروكلين" }, lat: 40.6892, lon: -73.9442, type: "A1", area: 1800, age: 55 },
        { label: { en: "Times Square, Manhattan", ar: "تايمز سكوير، مانهاتن" }, lat: 40.7589, lon: -73.9851, type: "D4", area: 950, age: 40 },
        { label: { en: "Hillcrest, Queens", ar: "هيلكريست، كوينز" }, lat: 40.7282, lon: -73.7949, type: "A1", area: 1600, age: 70 },
      ],
      // Map overlays. key = property in the choropleth GeoJSON. invert: lower is better.
      overlays: [
        { id: "psf",        key: "price_psf",                 group: "price",    fmt: "currency", label: { en: "Price per sq ft", ar: "السعر لكل قدم²" } },
        { id: "hotness",    key: "price_appreciation",        group: "price",    fmt: "pct",      label: { en: "Price growth", ar: "نمو الأسعار" } },
        { id: "income",     key: "median_income_nta",         group: "area",     fmt: "currency", label: { en: "Median income", ar: "متوسط الدخل" } },
        { id: "transit",    key: "dist_subway_m",             group: "area",     fmt: "distance", invert: true, label: { en: "Distance to subway", ar: "المسافة إلى المترو" } },
        { id: "crime",      key: "crime_rate_nta",            group: "area",     fmt: "rate",     invert: true, label: { en: "Crime rate", ar: "معدل الجريمة" } },
        { id: "noise",      key: "noise_density_nta",         group: "area",     fmt: "rate",     invert: true, label: { en: "Noise complaints", ar: "شكاوى الضوضاء" } },
        { id: "air",        key: "pm25_mean",                 group: "area",     fmt: "dec2",     invert: true, label: { en: "PM2.5 air pollution", ar: "تلوث الهواء PM2.5" } },
        { id: "no2",        key: "no2_mean",                  group: "area",     fmt: "dec2",     invert: true, label: { en: "NO₂ pollution", ar: "تلوث ثاني أكسيد النيتروجين" } },
        { id: "trees",      key: "tree_count_200m",           group: "area",     fmt: "count",    label: { en: "Street trees", ar: "أشجار الشوارع" } },
        { id: "rats",       key: "rat_density_nta",           group: "area",     fmt: "dec2",     invert: true, label: { en: "Rodent reports", ar: "بلاغات القوارض" } },
        { id: "heat311",    key: "heat_density_nta",          group: "area",     fmt: "dec2",     invert: true, label: { en: "Heating complaints", ar: "شكاوى التدفئة" } },
        { id: "hpd",        key: "hpd_viol_rate_nta",         group: "area",     fmt: "dec2",     invert: true, label: { en: "Housing violations", ar: "مخالفات الإسكان" } },
        { id: "livability", key: "livability_complaint_rate", group: "area",     fmt: "rate",     invert: true, label: { en: "311 complaints", ar: "بلاغات 311" } },
        { id: "population", key: "population_2020",           group: "area",     fmt: "count",    label: { en: "Population", ar: "عدد السكان" } },
        { id: "bldgage",    key: "building_age",              group: "area",     fmt: "years",    label: { en: "Building age", ar: "عمر المباني" } },
        { id: "airbnb",     key: "airbnb_count_500m",         group: "area",     fmt: "count",    label: { en: "Airbnb listings", ar: "إعلانات Airbnb" } },
        { id: "restaurant", key: "poi_restaurant_500m",       group: "area",     fmt: "count",    label: { en: "Restaurants", ar: "المطاعم" } },
        { id: "nightlife",  key: "poi_nightlife_500m",        group: "area",     fmt: "count",    label: { en: "Cafés & bars", ar: "المقاهي" } },
      ],
      activity: [
        { id: "heatmap", kind: "heatmap", label: { en: "Sales activity", ar: "نشاط المبيعات" } },
        { id: "sales",   kind: "sales",   label: { en: "Recent sales", ar: "المبيعات الأخيرة" } },
      ],
      transit: null,
    },

    riyadh: {
      id: "riyadh",
      name: { en: "Riyadh", ar: "الرياض" },
      switchLabel: "Riyadh · الرياض",
      center: [24.7136, 46.6753],
      zoom: 11, minZoom: 9, maxZoom: 18,
      maxBounds: [[24.20, 46.20], [25.30, 47.30]],
      coverage: { bbox: [[24.35, 46.30], [25.10, 47.20]] },
      currency: "SAR",
      currencyLabel: { en: "SAR", ar: "ر.س" },
      areaUnit: "m2",
      areaUnitLabel: { en: "m²", ar: "م²" },
      model: { name: "Stack v12", medape: 15.59, r2: 0.8014, features: 149 },
      api: {
        predict: "/predict/riyadh",
        layers: { choropleth: "/layers/district", heatmap: "/layers/riyadh-heatmap", listings: "/layers/listings" },
        stats: "/riyadh/stats",
      },
      batch: {
        endpoint: "/batch/riyadh",
        required: ["latitude", "longitude", "property_type", "area_sqm"],
        optional: ["year", "quarter"],
        text: ["property_type"],
        int: ["year", "quarter"],
        typeColumn: "property_type",
        example: [
          [24.7500, 46.6800, "شقة", 150],
          [24.8000, 46.7200, "فيلا", 400],
          [24.6900, 46.7100, "شقة", 120],
          [24.7200, 46.6500, "قطعة أرض-سكنى", 600],
          [24.7800, 46.7500, "عمارة", 800],
        ],
      },
      geocoder: { suffix: ", Riyadh, Saudi Arabia", countrycodes: "sa", viewbox: "46.30,24.35,47.20,25.10" },
      regions: null,
      // api = the exact value /predict/riyadh expects (Arabic MOJ categories)
      propertyTypes: [
        { id: "apartment", api: "شقة",            icon: "building-2", label: { en: "Apartment", ar: "شقة" } },
        { id: "villa",     api: "فيلا",           icon: "house",      label: { en: "Villa", ar: "فيلا" } },
        { id: "plot",      api: "قطعة أرض-سكنى",  icon: "land-plot",  label: { en: "Residential plot", ar: "أرض سكنية" } },
        { id: "building",  api: "عمارة",          icon: "building",   label: { en: "Building", ar: "عمارة" } },
      ],
      fields: [
        { id: "area", api: "area_sqm", kind: "number", unitKey: "area", min: 20, max: 20000, required: true, placeholder: 300 },
      ],
      moreFields: [
        { id: "year", api: "year", kind: "number", min: 2018, max: 2030, int: true, placeholder: 2026,
          label: { en: "Valuation year", ar: "سنة التقييم" },
          help: { en: "Year of the sale being valued. Leave empty for the latest quarter.", ar: "سنة الصفقة المراد تقييمها. اتركه فارغًا لاعتماد أحدث ربع." } },
      ],
      exampleAddresses: [
        { label: { en: "Al Wurud", ar: "حي الورود" }, lat: 24.7136, lon: 46.6753, type: "villa", area: 300 },
        { label: { en: "Al Dubbat", ar: "حي الضباط" }, lat: 24.6877, lon: 46.7219, type: "apartment", area: 150 },
        { label: { en: "Al Shuhada", ar: "حي الشهداء" }, lat: 24.7743, lon: 46.7382, type: "plot", area: 600 },
      ],
      overlays: [
        { id: "apt_price",    key: "district_median_price_sqm",  group: "price", fmt: "currency", label: { en: "Median price per m²", ar: "متوسط سعر المتر" } },
        { id: "price_trend",  key: "district_price_trend_slope", group: "price", fmt: "signed",   label: { en: "Price trend per quarter", ar: "اتجاه السعر الفصلي" } },
        { id: "price_index",  key: "rei_residential_qtr_idx",    group: "price", fmt: "dec1",     label: { en: "Price index", ar: "مؤشر الأسعار" } },
        { id: "metro_access", key: "dist_metro_m",               group: "area",  fmt: "distance", invert: true, label: { en: "Distance to metro", ar: "المسافة إلى المترو" } },
        { id: "metro_density",key: "metro_stations_1km",         group: "area",  fmt: "count",    label: { en: "Metro stations within 1 km", ar: "محطات المترو ضمن 1 كم" } },
        { id: "bus_access",   key: "bus_stops_500m",             group: "area",  fmt: "count",    label: { en: "Bus stops within 500 m", ar: "مواقف الحافلات ضمن 500 م" } },
        { id: "commercial",   key: "commercial_count_1km",       group: "area",  fmt: "count",    label: { en: "Shops & services", ar: "المتاجر والخدمات" } },
        { id: "connectivity", key: "riyadh_connectivity_score",  group: "area",  fmt: "dec0",     label: { en: "Connectivity score", ar: "مؤشر الترابط" } },
        { id: "air_quality",  key: "air_quality_score",          group: "area",  fmt: "dec0",     label: { en: "Air quality score", ar: "مؤشر جودة الهواء" } },
        { id: "air_no2",      key: "no2_nearest_mean",           group: "area",  fmt: "dec1",     invert: true, label: { en: "NO₂ level", ar: "مستوى ثاني أكسيد النيتروجين" } },
      ],
      activity: [
        { id: "heatmap",  kind: "heatmap",  label: { en: "Transaction activity", ar: "نشاط الصفقات" } },
        { id: "listings", kind: "listings", label: { en: "Asking-price listings", ar: "إعلانات العرض" } },
      ],
      transit: null,
    },
  };

  const DEFAULT_CITY = "nyc";
  const get = (id) => CITIES[id] || CITIES[DEFAULT_CITY];

  /* Point-in-coverage. Riyadh: bbox. NYC: NTA polygons when loaded (returns borough). */
  function inBBox(city, lat, lon) {
    const [[s, w], [n, e]] = city.coverage.bbox;
    return lat >= s && lat <= n && lon >= w && lon <= e;
  }

  g.THCities = { CITIES, DEFAULT_CITY, get, inBBox, ids: Object.keys(CITIES) };
})(window);
