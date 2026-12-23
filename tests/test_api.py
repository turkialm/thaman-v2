"""
THAMAN API — Unit Tests
========================
Run with:  pytest tests/ -v
"""


# ── Fixtures ──────────────────────────────────────────────────────────

BROOKLYN_A1 = {
    "latitude":          40.6892,
    "longitude":        -73.9442,
    "gross_square_feet": 1800,
    "building_age":      55,
    "bldgclass":         "A1",
    "borough":           3,
    "numfloors":         2,
    "residential_units": 1,
}

MANHATTAN_D4 = {
    "latitude":          40.7589,
    "longitude":        -73.9851,
    "gross_square_feet": 950,
    "building_age":      40,
    "bldgclass":         "D4",
    "borough":           1,
    "numfloors":         12,
    "residential_units": 1,
}

# ── Info endpoints ────────────────────────────────────────────────────

def test_root_serves_ui(client):
    """GET / should serve the map UI directly (200)."""
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 200


def test_security_headers_on_ui_api_and_errors(client):
    """Every response carries the browser security headers; framing is limited by CSP, not X-Frame-Options (HF embeds the app)."""
    for r in (client.get("/ui/"), client.get("/health"), client.get("/no-such-path")):
        assert r.headers["x-content-type-options"] == "nosniff"
        assert r.headers["referrer-policy"] == "strict-origin-when-cross-origin"
        assert "geolocation=(self)" in r.headers["permissions-policy"]
        assert "frame-ancestors 'self' https://huggingface.co" in r.headers["content-security-policy"]
        assert "object-src 'none'" in r.headers["content-security-policy"]
        assert "x-frame-options" not in r.headers


def test_api_info(client):
    """GET /api returns version and endpoint list."""
    response = client.get("/api")
    assert response.status_code == 200
    data = response.json()
    assert data["version"] == "2.2.0"
    assert "endpoints" in data


def test_health_ok(client):
    """GET /health returns model_loaded and spatial_loaded flags."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "model_loaded"   in data
    assert "spatial_loaded" in data
    assert "status"         in data


def test_bldgclasses_returns_list(client):
    """GET /bldgclasses returns a non-empty list of codes."""
    response = client.get("/bldgclasses")
    assert response.status_code == 200
    data = response.json()
    assert "bldgclasses" in data
    assert len(data["bldgclasses"]) > 10
    assert "A1" in data["bldgclasses"]


# ── Prediction endpoint ───────────────────────────────────────────────

def test_predict_brooklyn_a1(client):
    """Brooklyn A1 should return a realistic price ($300K–$3M)."""
    response = client.post("/predict", json=BROOKLYN_A1)
    assert response.status_code == 200
    data = response.json()
    assert "predicted_price"  in data
    assert "confidence_low"   in data
    assert "confidence_high"  in data
    assert "top_drivers"      in data
    assert 300_000 < data["predicted_price"] < 3_000_000


def test_predict_confidence_range(client):
    """Confidence low < predicted < high."""
    response = client.post("/predict", json=BROOKLYN_A1)
    assert response.status_code == 200
    data = response.json()
    assert data["confidence_low"] < data["predicted_price"] < data["confidence_high"]


def test_predict_manhattan_d4(client):
    """A Manhattan co-op apartment should price above a Queens (Flushing) co-op apartment."""
    r_qn = client.post("/predict", json={**MANHATTAN_D4, "latitude": 40.7590, "longitude": -73.8300, "borough": 4}).json()
    r_mn = client.post("/predict", json=MANHATTAN_D4).json()
    assert r_mn["valuation_method"] == r_qn["valuation_method"] == "building_comparables"
    assert r_mn["predicted_price"] > r_qn["predicted_price"]


def test_predict_shap_drivers(client):
    """top_drivers should contain feature, impact, direction."""
    response = client.post("/predict", json=BROOKLYN_A1)
    data = response.json()
    assert len(data["top_drivers"]) > 0
    for d in data["top_drivers"]:
        assert "feature"   in d
        assert "impact"    in d
        assert "direction" in d
        assert d["direction"] in ("positive", "negative")


def test_predict_spatial_features(client):
    """spatial_features should include subway and income keys."""
    response = client.post("/predict", json=BROOKLYN_A1)
    sf = response.json()["spatial_features"]
    assert "dist_subway_m"    in sf
    assert "median_income_nta" in sf
    assert sf["dist_subway_m"] > 0


def test_predict_invalid_out_of_nyc(client):
    """Coordinates outside NYC bounding box should return 422."""
    payload = {**BROOKLYN_A1, "latitude": 51.5074, "longitude": -0.1278}  # London
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_missing_required_field(client):
    """Missing required field should return 422."""
    payload = {k: v for k, v in BROOKLYN_A1.items() if k != "bldgclass"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_negative_sqft(client):
    """Negative gross_square_feet should return 422."""
    payload = {**BROOKLYN_A1, "gross_square_feet": -100}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


# ── Batch endpoint ────────────────────────────────────────────────────

def test_batch_two_properties(client):
    """Batch endpoint returns results for each property."""
    response = client.post("/batch", json=[BROOKLYN_A1, MANHATTAN_D4])
    assert response.status_code == 200
    data = response.json()
    assert data["count"] == 2
    assert all("predicted_price" in r for r in data["results"])


def test_batch_too_many(client):
    """Batch size > 50 should return 400."""
    payload = [BROOKLYN_A1] * 51
    response = client.post("/batch", json=payload)
    assert response.status_code == 400


# ── Nearby endpoint ───────────────────────────────────────────────────

def test_nearby_returns_sales(client):
    """GET /nearby should return at least 1 sale near Brooklyn."""
    response = client.get("/nearby?lat=40.6892&lon=-73.9442")
    assert response.status_code == 200
    data = response.json()
    assert "nearby" in data
    assert data["count"] > 0


def test_nearby_fields(client):
    """Each nearby sale should have required fields."""
    response = client.get("/nearby?lat=40.6892&lon=-73.9442&limit=3")
    data = response.json()
    for sale in data["nearby"]:
        assert "sale_price"  in sale
        assert "distance_m"  in sale
        assert "bldgclass"   in sale
        assert sale["sale_price"] > 0
        assert sale["distance_m"] >= 0


def test_nearby_invalid_coords(client):
    """Invalid coordinates should return 422."""
    response = client.get("/nearby?lat=999&lon=999")
    assert response.status_code == 422


# ── AVM QC block ──────────────────────────────────────────────────────

def test_predict_returns_avm_qc_block(client):
    """/predict response must include an avm_qc block."""
    data = client.post("/predict", json=BROOKLYN_A1).json()
    assert "avm_qc" in data, "avm_qc block missing from /predict response"
    assert data["avm_qc"] is not None


def test_avm_qc_has_required_fields(client):
    """avm_qc must contain all 2026 AVM standard fields."""
    qc = client.post("/predict", json=BROOKLYN_A1).json()["avm_qc"]
    for field in ["confidence_score", "confidence_grade", "segment_medape_pct",
                  "comparables_found", "comparables_radius_m", "sparse_market", "qc_flags"]:
        assert field in qc, f"Missing avm_qc field: {field}"


def test_avm_qc_confidence_score_range(client):
    """confidence_score must be an integer in [0, 100]."""
    qc = client.post("/predict", json=BROOKLYN_A1).json()["avm_qc"]
    assert isinstance(qc["confidence_score"], int)
    assert 0 <= qc["confidence_score"] <= 100


def test_avm_qc_comparable_count_non_negative(client):
    """comparables_found must be ≥ 0 and radius must be 800."""
    qc = client.post("/predict", json=BROOKLYN_A1).json()["avm_qc"]
    assert qc["comparables_found"] >= 0
    assert qc["comparables_radius_m"] == 800


def test_luxury_flag_for_high_price(client):
    """LUXURY_SEGMENT flag should appear when predicted price exceeds $3M."""
    data = client.post("/predict", json=MANHATTAN_D4).json()
    qc   = data["avm_qc"]
    # If the model predicts above $3M, the flag must be present
    if data["predicted_price"] > 3_000_000:
        assert "LUXURY_SEGMENT" in qc["qc_flags"]
    # qc_flags is always a list (may be empty)
    assert isinstance(qc["qc_flags"], list)


# ── Riyadh batch ──────────────────────────────────────────────────────

RIYADH_APT = {
    "latitude": 24.75, "longitude": 46.68,
    "property_type": "شقة", "area_sqm": 150.0,
}
RIYADH_VILLA = {
    "latitude": 24.80, "longitude": 46.72,
    "property_type": "فيلا", "area_sqm": 400.0,
}


def test_riyadh_batch_two_properties(client):
    """/batch/riyadh returns SAR estimates for each property."""
    response = client.post("/batch/riyadh", json=[RIYADH_APT, RIYADH_VILLA])
    assert response.status_code == 200
    data = response.json()
    assert data["count"] == 2
    for r in data["results"]:
        assert "predicted_total_sar" in r
        assert "predicted_price_sqm" in r
        assert r["predicted_total_sar"] > 0


def test_riyadh_batch_confidence_intervals(client):
    """Confidence bounds must bracket the point estimate."""
    data = client.post("/batch/riyadh", json=[RIYADH_APT]).json()
    r = data["results"][0]
    assert r["confidence_low_sar"]  < r["predicted_total_sar"]
    assert r["confidence_high_sar"] > r["predicted_total_sar"]
    assert r["confidence_low_sqm"]  < r["predicted_price_sqm"]
    assert r["confidence_high_sqm"] > r["predicted_price_sqm"]


def test_riyadh_batch_district_returned(client):
    """district_ar should be a non-empty Arabic string."""
    data = client.post("/batch/riyadh", json=[RIYADH_APT]).json()
    r = data["results"][0]
    assert r.get("district_ar"), "district_ar should be non-empty"


def test_riyadh_batch_too_many(client):
    """/batch/riyadh rejects > 50 properties."""
    response = client.post("/batch/riyadh", json=[RIYADH_APT] * 51)
    assert response.status_code == 400


def test_riyadh_batch_area_in_response(client):
    """area_sqm in response must match the input."""
    data = client.post("/batch/riyadh", json=[RIYADH_APT]).json()
    assert data["results"][0]["area_sqm"] == RIYADH_APT["area_sqm"]


# ── SEO / utility endpoints ───────────────────────────────────────────

def test_robots_txt(client):
    """GET /robots.txt returns plain text with sitemap reference."""
    r = client.get("/robots.txt")
    assert r.status_code == 200
    assert "User-agent" in r.text
    assert "sitemap.xml" in r.text
    assert r.headers["content-type"].startswith("text/plain")


def test_sitemap_xml(client):
    """GET /sitemap.xml returns valid XML with key URLs."""
    r = client.get("/sitemap.xml")
    assert r.status_code == 200
    assert "<urlset" in r.text
    assert "/ui" in r.text
    assert "/ui/batch.html" in r.text


def test_404_json_for_api_client(client):
    """Unknown route returns 404 JSON for non-browser clients."""
    r = client.get("/nonexistent-route-xyz")
    assert r.status_code == 404
    assert r.json().get("detail") is not None


def test_404_html_for_browser(client):
    """Unknown route returns 404 HTML when Accept: text/html."""
    r = client.get("/nonexistent-route-xyz", headers={"accept": "text/html"})
    assert r.status_code == 404
    assert "THAMAN" in r.text or "404" in r.text


def test_nyc_heatmap_prices_are_plausible(client):
    """median_price is in $K (historic API shape); median_price_usd is dollars. Both must agree and be
    plausible sale prices (a $2,600 'median' read as dollars was the trap)."""
    ntas = client.get("/layers/nyc-heatmap").json()["ntas"]
    assert len(ntas) > 150
    for n in ntas:
        assert 50_000 <= n["median_price_usd"] <= 100_000_000, n   # few-sale NTAs: whole buildings
        assert abs(n["median_price"] * 1000 - n["median_price_usd"]) <= 50, n


def test_metrics_live_accuracy(client):
    """/metrics live_accuracy feeds the analytics page: out-of-time rows for both cities + ranges."""
    la = client.get("/metrics").json()["live_accuracy"]
    ids = {r["id"] for r in la["rows"]}
    assert {"nyc_buildings", "nyc_apartments", "riyadh_deals"} <= ids
    for r in la["rows"]:
        assert 0 < r["after"] < 60 and r["n"] > 100
    assert {"nyc", "riyadh"} <= set(la["ranges"]) <= {"nyc", "riyadh", "jeddah"}
    assert la["monitor_baseline"]["riyadh"]["medape_pct"] > 0
    if "jeddah" in la["ranges"]:   # Jeddah Stack v1 loaded: its deed row and ranges are on the page too
        assert "jeddah_deeds" in ids and 70 < la["ranges"]["jeddah"]["coverage_pct"] < 95
