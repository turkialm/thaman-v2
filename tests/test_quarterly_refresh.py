"""scripts/quarterly_refresh_riyadh.py: the Suhail -> district x type x quarter medians step must
reproduce the trainer's rows exactly (otherwise refreshed lags drift from the feature definition)."""
import datetime as dt
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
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
