/* THAMAN feature dictionary (spec §6): model feature name → label (en/ar), Lucide icon,
   group (for the nearby panel) and value format. Shared by both cities.
   format: distance | count | currency | currency_area | area | years | pct | index | flag | none
   "none" = internal model value (encoding, log, lag) — shown by label only, never as a raw number.
   Unknown features fall back to the API's English description. */
const F = (en, ar, icon, group, format) => ({ en, ar, icon, group, format });

  const FEATURES = {
    // ── Property itself ──────────────────────────────────────────────────
    gross_square_feet:        F("Floor area", "مساحة البناء", "maximize", "property", "area"),
    area_sqm:                 F("Area", "المساحة", "maximize", "property", "area"),
    size_adjustment:          F("Size vs typical for this type", "الحجم مقارنة بالمعتاد لهذا النوع", "maximize", "property", "area"),
    market_calibration:       F("Market adjustment (recent sales)", "تعديل السوق (مبيعات حديثة)", "trending-up", "market", "none"),
    riyadh_index_rollforward: F("Riyadh price index since the latest open deeds", "مؤشر أسعار الرياض منذ آخر صكوك مفتوحة", "trending-up", "market", "none"),
    other_factors:            F("All other factors", "جميع العوامل الأخرى", "layers", "market", "none"),
    // Jeddah Stack v1 drivers (stack SHAP summed per group, models/jeddah.py)
    jeddah_type:              F("Property type", "نوع العقار", "building", "property", "none"),
    jeddah_size:              F("Area vs typical in this district", "المساحة مقارنة بالمعتاد في الحي", "maximize", "property", "area"),
    jeddah_location:          F("Location (distance to Al-Balad)", "الموقع (المسافة إلى البلد)", "map-pin", "transport", "none"),
    jeddah_district_price:    F("Recent deed prices in this district", "أسعار الصكوك الحديثة في الحي", "trending-up", "market", "currency_area"),
    jeddah_city_price:        F("Jeddah-wide price last quarter", "سعر جدة العام في الربع الماضي", "trending-up", "market", "currency_area"),
    jeddah_month:             F("Month of sale", "شهر البيع", "calendar", "market", "none"),
    dist_balad_m:             F("Distance to Al-Balad (historic centre)", "المسافة إلى البلد (وسط جدة التاريخي)", "landmark", "transport", "distance"),
    land_square_feet:         F("Land area", "مساحة الأرض", "maximize", "property", "area"),
    builtfar:                 F("Built floor-area ratio", "نسبة البناء المنفذة", "building", "property", "none"),
    bldg_vol_proxy:           F("Building size (area × floors)", "حجم المبنى (المساحة × الطوابق)", "building", "property", "none"),
    log_sqft_x_floors:        F("Floor area and height together", "المساحة والارتفاع معاً", "building", "property", "none"),
    log_land_sqft:            F("Land area", "مساحة الأرض", "maximize", "property", "none"),
    building_age:             F("Building age", "عمر المبنى", "calendar", "property", "years"),
    years_since_renovation:   F("Years since renovation", "سنوات منذ آخر ترميم", "calendar", "property", "years"),
    dob_reno_permit_count:    F("Renovation permits", "تصاريح الترميم", "file-text", "property", "count"),
    residential_units:        F("Residential units", "الوحدات السكنية", "bed-double", "property", "count"),
    numfloors:                F("Floors", "عدد الطوابق", "building", "property", "count"),
    bldgclass_encoded:        F("Building class", "تصنيف المبنى", "building", "property", "none"),
    is_single_fam:            F("Single-family home", "منزل لعائلة واحدة", "house", "property", "flag"),
    is_apartment:             F("Property type: apartment", "نوع العقار: شقة", "building", "property", "flag"),
    is_villa:                 F("Property type: villa", "نوع العقار: فيلا", "house", "property", "flag"),
    is_building:              F("Property type: building", "نوع العقار: عمارة", "building", "property", "flag"),
    is_residential_plot:      F("Property type: plot", "نوع العقار: أرض سكنية", "land-plot", "property", "flag"),
    assesstot:                F("Tax-assessed value", "القيمة التقديرية الضريبية", "wallet", "property", "currency"),
    assessland:               F("Assessed land value", "القيمة التقديرية للأرض", "wallet", "property", "currency"),
    log_exempt_amount:        F("Tax exemptions", "الإعفاءات الضريبية", "wallet", "property", "none"),
    bbl_hist_psf:             F("This lot's past sale price", "سعر البيع السابق لهذه القطعة", "clock", "market", "none"),
    prior_sale_price:         F("Previous sale of this property", "سعر البيع السابق لهذا العقار", "clock", "market", "none"),
    far_utilization:          F("Share of allowed floor area built", "نسبة المساحة المبنية من المسموح", "building", "property", "none"),

    // ── Location & neighbourhood price level ─────────────────────────────
    nta_bldg_encoded:         F("Neighbourhood × building type", "الحي × نوع المبنى", "map-pin", "market", "none"),
    nta_encoded:              F("Neighbourhood", "الحي", "map-pin", "market", "none"),
    district_lat:             F("Location (north–south)", "الموقع (شمال–جنوب)", "map-pin", "market", "none"),
    district_lon:             F("Location (east–west)", "الموقع (شرق–غرب)", "map-pin", "market", "none"),
    nta_median_psf:           F("Neighbourhood price per sq ft", "سعر القدم المربع في الحي", "wallet", "market", "none"),
    nta_bt_lag1q_mean_logp:   F("Neighbourhood prices last quarter", "أسعار الحي في الربع الماضي", "trending-up", "market", "none"),
    nta_bt_lag2q_mean_logp:   F("Recent neighbourhood prices", "الأسعار الحديثة في الحي", "trending-up", "market", "none"),
    nta_sale_count:           F("Neighbourhood sales volume", "حجم المبيعات في الحي", "bar-chart-3", "market", "count"),
    dist_midtown_manhattan_m: F("Distance to city centre", "المسافة إلى مركز المدينة", "ruler", "transport", "distance"),
    dist_downtown_brooklyn_m: F("Distance to Downtown Brooklyn", "المسافة إلى وسط بروكلين", "ruler", "transport", "distance"),
    dist_downtown_manhattan_m: F("Distance to the financial district", "المسافة إلى الحي المالي", "ruler", "transport", "distance"),
    dist_long_island_city_m:  F("Distance to the second business hub", "المسافة إلى مركز الأعمال الثاني", "ruler", "transport", "distance"),
    log_deed_count:           F("Recent sales volume", "حجم الصفقات الأخيرة", "bar-chart-3", "market", "none"),
    district_type_encoded:    F("District × property type", "الحي × نوع العقار", "map-pin", "market", "none"),
    district_encoded:         F("District price level", "مستوى أسعار الحي", "map-pin", "market", "none"),
    district_recent_encoded:  F("Recent district price level", "مستوى أسعار الحي مؤخراً", "map-pin", "market", "none"),
    district_type_lag1q_psqm: F("District price last quarter (this type)", "سعر الحي الربع الماضي (لهذا النوع)", "trending-up", "market", "none"),
    district_type_lag2q_psqm: F("District price two quarters ago (this type)", "سعر الحي قبل ربعين (لهذا النوع)", "trending-up", "market", "none"),
    district_lag1q_median_psqm: F("District price last quarter", "سعر الحي في الربع الماضي", "trending-up", "market", "none"),
    district_lag_momentum:    F("Recent district price change", "تغيّر سعر الحي مؤخراً", "trending-up", "market", "none"),
    district_lag2q_median_psqm: F("District price two quarters ago", "سعر الحي قبل ربعين", "trending-up", "market", "none"),
    district_median_price_sqm:  F("District median price", "متوسط سعر الحي", "wallet", "market", "currency_area"),
    rei_type_idx:             F("Price index for this type", "مؤشر الأسعار لهذا النوع", "trending-up", "market", "none"),
    rei_residential_qtr_idx:  F("Residential price index", "مؤشر أسعار السكني", "trending-up", "market", "index"),
    rei_apt_idx:              F("Apartment price index", "مؤشر أسعار الشقق", "trending-up", "market", "index"),
    rei_qoq_change:           F("Quarterly price-index change", "التغير الفصلي في مؤشر الأسعار", "trending-up", "market", "none"),
    sale_year:                F("Valuation year", "سنة التقييم", "calendar", "market", "none"),
    avg_saudi_salary_yr:      F("Average salary", "متوسط الرواتب", "wallet", "market", "none"),
    salary_yoy_change:        F("Salary growth", "نمو الرواتب", "wallet", "market", "none"),
    mortgage_rate_30yr:       F("30-year mortgage rate", "فائدة الرهن لـ30 سنة", "wallet", "market", "pct"),

    // ── Transport ────────────────────────────────────────────────────────
    dist_subway_m:            F("Nearest subway station", "أقرب محطة مترو", "train-front", "transport", "distance"),
    subway_dist_m:            F("Nearest subway station", "أقرب محطة مترو", "train-front", "transport", "distance"),
    nearest_station_is_express: F("Express station nearby", "محطة قطار سريع قريبة", "train-front", "transport", "flag"),
    dist_bus_m:               F("Nearest bus stop", "أقرب موقف حافلات", "bus", "transport", "distance"),
    dist_commuter_rail_m:     F("Nearest commuter rail", "أقرب قطار ضواحٍ", "train-front", "transport", "distance"),
    commuter_rail_1km:        F("Commuter rail within 1 km", "قطارات الضواحي ضمن 1 كم", "train-front", "transport", "count"),
    citibike_500m:            F("Bike-share docks within 500 m", "محطات الدراجات ضمن 500 م", "bike", "transport", "count"),
    dist_citibike_m:          F("Nearest bike-share dock", "أقرب محطة دراجات", "bike", "transport", "distance"),
    dist_metro_m:             F("Nearest metro station", "أقرب محطة مترو", "train-front", "transport", "distance"),
    log_dist_metro_m:         F("Distance to metro", "المسافة إلى المترو", "train-front", "transport", "none"),
    metro_stations_1km:       F("Metro stations within 1 km", "محطات المترو ضمن 1 كم", "train-front", "transport", "count"),
    metro_500m:               F("Metro within 500 m", "مترو ضمن 500 م", "train-front", "transport", "flag"),
    metro_1km:                F("Metro within 1 km", "مترو ضمن 1 كم", "train-front", "transport", "flag"),
    nearest_metro_line:       F("Nearest metro line", "أقرب خط مترو", "train-front", "transport", "none"),
    bus_stops_500m:           F("Bus stops within 500 m", "مواقف الحافلات ضمن 500 م", "bus", "transport", "count"),
    dist_kafd_m:              F("Distance to the King Abdullah Financial District", "المسافة إلى مركز الملك عبدالله المالي", "ruler", "transport", "distance"),
    log_dist_kafd_m:          F("Distance to the King Abdullah Financial District", "المسافة إلى مركز الملك عبدالله المالي", "ruler", "transport", "none"),
    dist_old_city_m:          F("Distance to the old city centre", "المسافة إلى وسط الرياض القديم", "ruler", "transport", "distance"),
    log_dist_old_city_m:      F("Distance to the old city centre", "المسافة إلى وسط الرياض القديم", "ruler", "transport", "none"),
    log_ta_timeadj_psqm:      F("District plot price moved to this quarter", "سعر أراضي الحي محدَّثاً لهذا الربع", "trending-up", "market", "none"),
    ta_stale:                 F("Quarters since the district's last plot deeds", "أرباع منذ آخر صكوك أراضٍ في الحي", "calendar", "market", "none"),
    ta_log_ratio:             F("Plot price index since the district's last deeds", "مؤشر أسعار الأراضي منذ آخر صكوك الحي", "trending-up", "market", "none"),
    ta_stale_x_ratio:         F("Index move and age of the last deeds", "تغيّر المؤشر مع عمر آخر الصكوك", "trending-up", "market", "none"),
    ta_mom:                   F("Plot price index, last quarter's change", "مؤشر أسعار الأراضي، تغيّر الربع الماضي", "trending-up", "market", "none"),
    ta_yoy:                   F("Plot price index, yearly change", "مؤشر أسعار الأراضي، التغيّر السنوي", "trending-up", "market", "none"),
    ta_last_n:                F("Deeds behind the district's last plot price", "عدد الصكوك خلف آخر سعر أراضٍ في الحي", "layers", "market", "none"),
    district_lag1q_std_psqm:  F("District price spread last quarter", "تفاوت أسعار الحي في الربع الماضي", "trending-up", "market", "none"),
    sale_quarter_cos:         F("Time of year", "وقت السنة", "calendar", "market", "none"),
    riyadh_connectivity_score: F("Connectivity score", "مؤشر الترابط", "trending-up", "transport", "index"),

    // ── Education ────────────────────────────────────────────────────────
    dist_school_m:            F("Nearest school", "أقرب مدرسة", "graduation-cap", "education", "distance"),
    school_district:          F("School district", "المنطقة التعليمية", "graduation-cap", "education", "none"),
    district_avg_score:       F("School test scores", "نتائج المدارس", "graduation-cap", "education", "index"),
    dist_university_m:        F("Nearest university", "أقرب جامعة", "graduation-cap", "education", "distance"),
    university_count_500m:    F("Universities within 500 m", "الجامعات ضمن 500 م", "graduation-cap", "education", "count"),
    poi_library_500m:         F("Libraries within 500 m", "المكتبات ضمن 500 م", "graduation-cap", "education", "count"),
    dist_library_m:           F("Nearest library", "أقرب مكتبة", "graduation-cap", "education", "distance"),
    library_count_500m:       F("Libraries within 500 m", "المكتبات ضمن 500 م", "graduation-cap", "education", "count"),
    poi_childcare_500m:       F("Childcare within 500 m", "دور الحضانة ضمن 500 م", "graduation-cap", "education", "count"),

    // ── Amenities ────────────────────────────────────────────────────────
    dist_park_m:              F("Nearest park", "أقرب حديقة", "trees", "amenities", "distance"),
    dist_large_park_m:        F("Nearest large park", "أقرب حديقة كبيرة", "trees", "amenities", "distance"),
    dist_flagship_park_m:     F("Nearest major park", "أقرب حديقة رئيسية", "trees", "amenities", "distance"),
    dist_waterfront_m:        F("Distance to waterfront", "المسافة إلى الواجهة المائية", "waves", "amenities", "distance"),
    waterfront_200m:          F("Waterfront within 200 m", "واجهة مائية ضمن 200 م", "waves", "amenities", "flag"),
    tree_count_200m:          F("Street trees within 200 m", "أشجار الشوارع ضمن 200 م", "trees", "amenities", "count"),
    dist_hospital_m:          F("Nearest hospital", "أقرب مستشفى", "hospital", "amenities", "distance"),
    dist_clinic_m:            F("Nearest clinic", "أقرب عيادة", "hospital", "amenities", "distance"),
    clinic_count_500m:        F("Clinics within 500 m", "العيادات ضمن 500 م", "hospital", "amenities", "count"),
    poi_urgent_care_500m:     F("Urgent care within 500 m", "مراكز الطوارئ ضمن 500 م", "hospital", "amenities", "count"),
    dist_pharmacy_m:          F("Nearest pharmacy", "أقرب صيدلية", "hospital", "amenities", "distance"),
    pharmacy_count_500m:      F("Pharmacies within 500 m", "الصيدليات ضمن 500 م", "hospital", "amenities", "count"),
    poi_pharmacy_500m:        F("Pharmacies within 500 m", "الصيدليات ضمن 500 م", "hospital", "amenities", "count"),
    dist_mosque_m:            F("Nearest mosque", "أقرب مسجد", "landmark", "amenities", "distance"),
    dist_mall_m:              F("Nearest mall", "أقرب مجمع تجاري", "shopping-bag", "amenities", "distance"),
    dist_supermarket_m:       F("Nearest supermarket", "أقرب سوق تموينية", "shopping-bag", "amenities", "distance"),
    supermarket_count_500m:   F("Supermarkets within 500 m", "الأسواق التموينية ضمن 500 م", "shopping-bag", "amenities", "count"),
    poi_grocery_500m:         F("Grocery stores within 500 m", "محلات البقالة ضمن 500 م", "shopping-bag", "amenities", "count"),
    commercial_count_1km:     F("Shops & services within 1 km", "المتاجر والخدمات ضمن 1 كم", "store", "amenities", "count"),
    poi_count_500m:           F("Places within 500 m", "الأماكن ضمن 500 م", "store", "amenities", "count"),
    poi_restaurant_500m:      F("Restaurants within 500 m", "المطاعم ضمن 500 م", "store", "amenities", "count"),
    dist_restaurant_m:        F("Nearest restaurant", "أقرب مطعم", "store", "amenities", "distance"),
    restaurant_count_500m:    F("Restaurants within 500 m", "المطاعم ضمن 500 م", "store", "amenities", "count"),
    poi_cafe_500m:            F("Cafés within 500 m", "المقاهي ضمن 500 م", "store", "amenities", "count"),
    dist_coffee_m:            F("Nearest café", "أقرب مقهى", "store", "amenities", "distance"),
    coffee_count_500m:        F("Cafés within 500 m", "المقاهي ضمن 500 م", "store", "amenities", "count"),
    poi_bar_500m:             F("Bars within 500 m", "الحانات ضمن 500 م", "store", "amenities", "count"),
    poi_gym_500m:             F("Gyms within 500 m", "النوادي الرياضية ضمن 500 م", "store", "amenities", "count"),
    dist_gym_m:               F("Nearest gym", "أقرب نادٍ رياضي", "store", "amenities", "distance"),
    gym_count_500m:           F("Gyms within 500 m", "النوادي الرياضية ضمن 500 م", "store", "amenities", "count"),
    dist_sports_m:            F("Nearest sports facility", "أقرب منشأة رياضية", "store", "amenities", "distance"),
    sports_count_500m:        F("Sports facilities within 500 m", "المنشآت الرياضية ضمن 500 م", "store", "amenities", "count"),
    poi_cinema_500m:          F("Cinemas within 500 m", "دور السينما ضمن 500 م", "store", "amenities", "count"),
    dist_cinema_m:            F("Nearest cinema", "أقرب سينما", "store", "amenities", "distance"),
    cinema_count_500m:        F("Cinemas within 500 m", "دور السينما ضمن 500 م", "store", "amenities", "count"),
    poi_atm_500m:             F("ATMs within 500 m", "أجهزة الصراف ضمن 500 م", "wallet", "amenities", "count"),
    dist_atm_m:               F("Nearest ATM", "أقرب صراف آلي", "wallet", "amenities", "distance"),
    atm_count_500m:           F("ATMs within 500 m", "أجهزة الصراف ضمن 500 م", "wallet", "amenities", "count"),
    poi_beauty_500m:          F("Salons within 500 m", "صالونات التجميل ضمن 500 م", "store", "amenities", "count"),
    poi_hotel_500m:           F("Hotels within 500 m", "الفنادق ضمن 500 م", "building-2", "amenities", "count"),
    airbnb_count_500m:        F("Airbnb listings within 500 m", "إعلانات Airbnb ضمن 500 م", "house", "amenities", "count"),

    // ── Safety & demographics ────────────────────────────────────────────
    crime_rate_nta:           F("Crime rate (per 1,000 residents)", "معدل الجريمة (لكل 1,000 ساكن)", "shield", "safety", "dec1"),
    noise_density_nta:        F("Noise complaints (per 1,000)", "شكاوى الضوضاء (لكل 1,000)", "shield", "safety", "dec1"),
    median_income_nta:        F("Median household income", "متوسط دخل الأسرة", "wallet", "safety", "currency"),
    log_tract_median_income:  F("Local income level", "مستوى الدخل المحلي", "wallet", "safety", "none"),
    pm25_mean:                F("PM2.5 air pollution", "تلوث الهواء PM2.5", "waves", "safety", "dec2"),
    no2_mean:                 F("NO₂ air pollution", "تلوث ثاني أكسيد النيتروجين", "waves", "safety", "dec2"),
    no2_nearest_mean:         F("NO₂ air pollution", "تلوث ثاني أكسيد النيتروجين", "waves", "safety", "dec1"),
    o3_nearest_mean:          F("Ozone air pollution", "تلوث الأوزون", "waves", "safety", "dec1"),
    air_quality_score:        F("Air quality score", "مؤشر جودة الهواء", "waves", "safety", "index"),
    in_flood_zone:            F("Flood-zone share", "نسبة منطقة الفيضان", "waves", "safety", "pct_share"),
    is_historic_dist:         F("Historic-district share", "نسبة الحي التاريخي", "landmark", "projects", "pct_share"),
    is_landmark:              F("Landmark building", "مبنى تراثي", "landmark", "projects", "flag"),
  };

  /* Format a raw feature value for display. units: { area, currency } from the city. */
  function formatValue(feature, value, { lang = "en", areaUnitLabel, currency } = {}) {
    const d = FEATURES[feature];
    if (!d || value == null || !isFinite(value)) return "";
    const loc = lang === "ar" ? "ar-SA-u-nu-latn" : "en-US";
    const n = (v, frac = 0) => new Intl.NumberFormat(loc, { maximumFractionDigits: frac }).format(v);
    const km = lang === "ar" ? "كم" : "km", m = lang === "ar" ? "م" : "m";
    switch (d.format) {
      case "distance": return value >= 1000 ? `${n(value / 1000, 1)} ${km}` : `${n(Math.round(value / 10) * 10)} ${m}`;
      case "count":    return n(value);
      case "area":     return `${n(value)} ${areaUnitLabel || ""}`.trim();
      case "years":    return `${n(value)} ${lang === "ar" ? "سنة" : "years"}`;
      case "currency": return currency ? new Intl.NumberFormat(loc, { style: "currency", currency, maximumFractionDigits: 0 }).format(value) : n(value);
      case "currency_area": return currency ? `${new Intl.NumberFormat(loc, { style: "currency", currency, maximumFractionDigits: 0 }).format(value)}/${areaUnitLabel || ""}` : n(value);
      case "pct":      return `${n(value, 2)}%`;
      case "pct_share": return `${n(value * 100)}%`;
      case "index":    return n(value, 1);
      case "dec1":     return n(value, 1);
      case "dec2":     return n(value, 2);
      case "flag":     return value >= 0.5 ? (lang === "ar" ? "نعم" : "Yes") : (lang === "ar" ? "لا" : "No");
      default:         return "";
    }
  }

  /* Label/icon for any feature; falls back to the API description. */
  function describe(feature, lang = "en", apiDescription = "") {
    const d = FEATURES[feature];
    if (d) return { label: d[lang] || d.en, icon: d.icon, group: d.group, format: d.format };
    const fallback = apiDescription || feature.replace(/_/g, " ");
    return { label: fallback, icon: "info", group: "market", format: "none" };
  }

  export { FEATURES, describe, formatValue };
