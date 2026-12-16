"""scripts/refresh/quarterly_refresh_riyadh.py: the Suhail -> district x type x quarter medians step must
reproduce the trainer's rows exactly (otherwise refreshed lags drift from the feature definition)."""
import datetime as dt
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "refresh"))
import quarterly_refresh_riyadh as Q  # noqa: E402

SRC = Q.CANON if Q.CANON.exists() else Q.SEED


@pytest.mark.skipif(not SRC.exists(), reason="Suhail deal history not present (local data only)")
def test_medians_step_reproduces_trainer_rows(tmp_path, monkeypatch):
    work = tmp_path / "medians.csv"
    shutil.copy(Q.MEDIANS, work)
    monkeypatch.setattr(Q, "MEDIANS", work)
    pd.read_csv(work, encoding="utf-8-sig").assign(y_true_psqm=1.0).to_csv(work, index=False, encoding="utf-8-sig")
    Q.step_medians(pd.read_csv(SRC, dtype=str), dt.date(2026, 12, 9))
    got = pd.read_csv(work, encoding="utf-8-sig")
    want = pd.read_csv(Q.MEDIANS.__class__(ROOT / "data/processed/riyadh_district_type_quarter_medians.csv"), encoding="utf-8-sig")
    k = ["district_ar", "quarter_id", "is_apartment", "is_villa", "is_residential_plot", "is_building"]
    m = want[want.quarter_id >= Q.FIRST_SUHAIL_Q].merge(got, on=k, suffixes=("", "_got"))
    assert len(m) == (want.quarter_id >= Q.FIRST_SUHAIL_Q).sum()
    assert (m.y_true_psqm - m.y_true_psqm_got).abs().max() < 1e-6
    assert (m.deed_counts == m.deed_counts_got).all()


def test_quarter_gate():
    assert Q.quarter_ok(20264, dt.date(2026, 11, 15))       # Q4 started Oct 1 -> 45 days by Nov 15
    assert not Q.quarter_ok(20271, dt.date(2027, 1, 20))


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


def test_refresh_reports_missing_cell_apartment_count():
    """The apartment nearest-district decision waits on >= 50 no-cell deals: the refresh must report the count,
    from a repo script (the A/B lived only in a scratch folder before 2026-12-13)."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    s = (root / "scripts/experiments/riyadh_missing_cell_fallbacks.py").read_text()
    assert "def count_missing" in s and "APT_BAR = 50" in s
    assert '"scripts/experiments/riyadh_missing_cell_fallbacks.py", "--count"' in (root / "scripts/refresh/quarterly_refresh_riyadh.py").read_text()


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
