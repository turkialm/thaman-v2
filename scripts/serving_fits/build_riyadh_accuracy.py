"""
build_riyadh_accuracy.py
========================
What each Riyadh accuracy figure measures, in one tracked file the API reads (data/processed/riyadh_accuracy.json).

- deeds: MedAPE of the served price (point-in-time raw score x size adjustment) on single MOJ open deeds the
  model never trained on (2026 Q1 on), overall and per type. The result card's "typical error" falls back to it
  for districts without their own deed figure (district_medape, >= 20 deeds), instead of the cell holdout.
- holdout_cells: the trainer's time holdout (models/riyadh_meta.json). One row = district x type x quarter median
  of >= 3 deeds, so it is lower than a single deed's error.
- cv_unseen_district: cross-validation with in-fold district stats (L-43, EXP=cvfix): the district's own earlier prices
  (lags) stay, so it measures a district with known price history (key name kept for the API). The 3-seed mean of
  models/candidates/cvfix_v18_s*/riyadh_meta.json `cv_honest`. Kept from the previous file when the candidates
  are not on this machine.
- cv_leaky: the OOF the live meta still carries (district stats computed on all rows); never quote as accuracy.

  python scripts/serving_fits/build_riyadh_accuracy.py
"""
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "serving_fits"))
import fit_riyadh_size_adjustment as A  # noqa: E402

OUT = ROOT / "data/processed/riyadh_accuracy.json"
META = ROOT / "models/riyadh_meta.json"
CV_SEEDS = (42, 7, 2026)


def q_label(q):
    return f"{int(q) // 10} Q{int(q) % 10}"


def main():
    meta = json.loads(META.read_text(encoding="utf-8"))
    old = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}

    p = A.load()
    size = json.loads((ROOT / "data/processed/riyadh_size_adjustment.json").read_text(encoding="utf-8"))["types"]
    p["ape"] = np.abs(A.crossfit_pred(p) / p.psqm - 1) * 100       # L-44: size fit of the other quarters
    p["ape_in"] = np.abs(A.apply(p, size) / p.psqm - 1) * 100      # served table, in-sample (report only)
    deeds = {
        "medape_pct": round(float(p.ape.median()), 2),
        "n": int(len(p)),
        "by_type": {t: {"medape_pct": round(float(g.ape.median()), 2), "n": int(len(g))} for t, g in p.groupby("ptype")},
        "period": f"{q_label(p.q.min())} – {q_label(p.q.max())}",
        "what": "single MOJ open deeds the model never trained on, served price (point in time); size adjustment "
                "fitted on the other quarter's deeds (cross-fit, L-44)",
        "in_sample_medape_pct": round(float(p.ape_in.median()), 2),
    }
    if "iqr_out" in p:      # L-45: every deed counts; the old figure (IQR outliers dropped by their own price) next to it
        c = p[~p.iqr_out.astype(bool)]
        deeds["n_iqr_outliers"] = int(p.iqr_out.astype(bool).sum())
        deeds["clean_deeds_medape_pct"] = round(float(c.ape.median()), 2)
        deeds["clean_deeds_by_type"] = {t: round(float(g.ape.median()), 2) for t, g in c.groupby("ptype")}
        deeds["what"] += "; every deed, the cleaner's IQR outliers included (L-45)"
    v18 = old.get("deeds", {}).get("v18")
    if v18:
        deeds["v18"] = v18

    cv = old.get("cv_unseen_district")
    runs = [ROOT / f"models/candidates/cvfix_v18_s{s}/riyadh_meta.json" for s in CV_SEEDS]
    if cv is None and all(r.exists() for r in runs):   # keep an existing figure (the hybrid's comes from 17_cv_hybrid.py)
        h = [json.loads(r.read_text(encoding="utf-8"))["cv_honest"] for r in runs]
        cv = {"r2": round(float(np.mean([x["oof_r2"] for x in h])), 4),
              "medape_pct": round(float(np.mean([x["oof_medape_pct"] for x in h])), 2),
              "seeds": {str(s): x["oof_medape_pct"] for s, x in zip(CV_SEEDS, h)},
              "what": "5-fold GroupKFold by district, district stats from the training folds only (district price history kept; L-43)"}

    out = {
        "model_version": meta.get("model_version"),
        "built": date.today().isoformat(),
        "deeds": deeds,
        "holdout_cells": {"r2": meta.get("holdout_r2"), "medape_pct": meta.get("holdout_medape_pct"),
                          "n": meta.get("holdout_rows"),
                          "what": "MOJ 2026 Q1–Q2 district × type × quarter cells (median of >= 3 deeds each)"},
        "cv_unseen_district": cv,
        "cv_no_history": old.get("cv_no_history"),   # EXP=cvfixlag (lags hidden too), written by hand from APT_CHECK.md
        "cv_leaky": {"r2": meta.get("oof_r2"), "medape_pct": meta.get("oof_medape_pct"),
                     "what": "district stats computed on all rows before CV (leaky; not an accuracy figure)"},
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: (v.get("medape_pct") if isinstance(v, dict) else v) for k, v in out.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
