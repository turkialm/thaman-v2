"""GASTAT Riyadh-region price index for the serving roll-forward (api/main.py _riyadh_index_log).

Riyadh's open deed lags end at the lag map's quarter (meta serving_lags_asof_quarter; MOJ moved Riyadh to the
Real Estate Registry after 2026 Q2). The served price is moved by the Riyadh-region Real Estate Price Index from
that quarter to the latest published quarter before the request (3 seeds, research_notes/riyadh_repi_2026-12:
2 quarters behind 25.77 -> 25.67%, 3 behind 26.94 -> 26.60%). The REI *feature* (rei_clean) is NOT refreshed:
a fresh REI next to stale lags scored worse (L-42).

Source: the newest REPI_<year>_Q<n>.xlsx (GASTAT, Saudi Open Data), sheet 3 "Time Series of the Index ... by
Administrative Region", Riyadh index column.

    python scripts/serving_fits/build_riyadh_index_rollforward.py [path/to/REPI_YYYY_Qn.xlsx]
"""
import datetime
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "data/new_data_2026-12-09/riyadh/gastat_rei"
OUT = ROOT / "data/processed/riyadh_index_rollforward.json"
QN = {"الربع الأول": 1, "الربع الثاني": 2, "الربع الثالث": 3, "الربع الرابع": 4}


def newest_file() -> Path:
    files = sorted(SRC_DIR.glob("REPI_*_Q*.xlsx"), key=lambda p: tuple(map(int, re.findall(r"(\d{4})_Q(\d)", p.name)[0])))
    if not files:
        raise SystemExit(f"no REPI_*.xlsx in {SRC_DIR}")
    return files[-1]


def riyadh_series(path: Path) -> dict:
    d = pd.read_excel(path, sheet_name="3", header=None)
    hdr = [str(v).strip() for v in d.iloc[8].tolist()]
    col = hdr.index("Riyadh")
    out, yr = {}, None
    for i in range(11, len(d)):
        y = str(d.iloc[i, 0]).strip()
        if y[:4].isdigit():
            yr = int(float(y[:4]))
        q = QN.get(str(d.iloc[i, 1]).strip())
        if q and yr:
            out[str(yr * 10 + q)] = float(str(d.iloc[i, col]).strip())
    return out


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else newest_file()
    s = riyadh_series(path)
    doc = {"source": f"GASTAT Real Estate Price Index ({path.name}), Riyadh administrative region, 2023=100; Saudi Open Data",
           "built": datetime.date.today().isoformat(), "latest_quarter": int(max(s, key=int)), "riyadh_region": s}
    OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(s)} quarters, latest {doc['latest_quarter']} = {s[str(doc['latest_quarter'])]}")


if __name__ == "__main__":
    main()
