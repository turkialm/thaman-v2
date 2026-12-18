"""Riyadh serving cells and refresh (v17, open data only) + the NYC rolling-sales refresh parser."""
import sys
from pathlib import Path

import numpy as np
import pytest  # noqa: F401  (used by the NYC refresh test below)
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data/processed"


def test_moj_cells_in_serving_table_reproduce_the_trainer_rule():
    """The 2025 Q4 - 2026 Q2 rows of the serving cell table are the trainer's MOJ cells (train_riyadh_stack.py
    EXP=mojext): per district x quarter x area-rule type, median SAR/m2 of the open deeds, >= 3 deeds, 500-50k."""
    deeds = pd.read_csv(PROC / "riyadh_moj_deeds.csv", encoding="utf-8-sig")
    deeds = deeds[deeds.q >= 20254].drop_duplicates("deal_ref")
    deeds["is_apartment"] = (deeds.type == "apartment").astype(int)
    want = (deeds.groupby(["district_ar", "q", "is_apartment"]).psqm.agg(["median", "size"]).reset_index()
            .rename(columns={"q": "quarter_id"}))
    want = want[(want["size"] >= 3) & want["median"].between(500, 50_000)]
    got = pd.read_csv(PROC / "riyadh_district_type_quarter_medians.csv", encoding="utf-8-sig")
    got = got[got.quarter_id >= 20254]
    assert len(got) and set(got.is_villa) == {0} and set(got.is_building) == {0}     # MOJ has no villa/building type
    m = got.merge(want, on=["district_ar", "quarter_id", "is_apartment"], how="left", validate="1:1")
    assert m["median"].notna().all(), "a serving cell with no MOJ deed cell behind it"
    assert np.allclose(m.y_true_psqm, m["median"]) and (m.deed_counts == m["size"]).all()


def test_riyadh_refresh_uses_open_data_only():
    """No Suhail step (its terms forbid using its data): the refresh rebuilds the serving fits from MOJ / REGA files."""
    src = (ROOT / "scripts/refresh/quarterly_refresh_riyadh.py").read_text(encoding="utf-8")
    code = src.split('"""', 2)[2].lower()
    assert "suhail" not in code and "fetch" not in code
    for step in ("clean_moj_deeds.py", "score_riyadh_deals_pit.py", "fit_riyadh_size_adjustment.py",
                 "fit_conformal_riyadh.py", "fit_riyadh_district_medape.py"):
        assert step in src


def test_nyc_refresh_clean_parses_rolling_sales():
    """quarterly_refresh_nyc.clean: export column names, '2,021'-style numbers, BBL, dedup key."""
    import pandas as pd
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts" / "refresh"))
    import quarterly_refresh_nyc as Q
    raw = pd.DataFrame({"borough": ["1"], "block": ["372"], "lot": ["1001"], "ease_ment": [None],
                        "building_class_at_time_of": ["R4"], "address": [" 272 EAST 3 STREET, 5D "],
                        "apartment_number": ["5D"], "gross_square_feet": ["2,021"], "sale_price": ["1,250,000"],
                        "sale_date": ["2026-11-03T00:00:00.000"]})
    d = Q.clean(raw)
    assert d.bbl.iloc[0] == 1_003_721_001
    assert d.gross_square_feet.iloc[0] == 2021 and d.sale_price.iloc[0] == 1_250_000
    assert d.building_class_at_time_of_sale.iloc[0] == "R4" and "easement" in d
    assert str(d.sale_date.iloc[0].date()) == "2026-11-03"
    assert set(Q.KEY) <= set(d.columns)


def test_nyc_refresh_refuses_while_frozen(monkeypatch):
    """NYC frozen 2026-12-16: the refresh must exit before touching data unless --unfreeze."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "refresh"))
    import quarterly_refresh_nyc as Q
    monkeypatch.setattr(sys, "argv", ["quarterly_refresh_nyc.py", "--no-tests"])
    called = []
    monkeypatch.setattr(Q, "monitor", lambda: called.append(1) or {})
    with pytest.raises(SystemExit) as e:
        Q.main()
    assert "frozen" in str(e.value) and not called
