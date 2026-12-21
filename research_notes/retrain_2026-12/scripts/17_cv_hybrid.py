"""
17_cv_hybrid.py: leak-free unseen-district CV (L-43, EXP=cvfix) of the Riyadh hybrid: plot rows take the plots
model's honest OOF, every other row v18's (same rows, same GroupKFold folds). 3 seeds; writes the hybrid figure
into data/processed/riyadh_accuracy.json (cv_unseen_district) for the site.

  python research_notes/retrain_2026-12/scripts/17_cv_hybrid.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WT = Path(__file__).resolve().parents[3]
SEEDS = (42, 7, 2026)
KEY = ["district_ar", "quarter_id", "is_apartment", "is_villa", "is_residential_plot", "is_building"]


def stats(y, p):
    ly, lp = np.log1p(y), np.log1p(p)
    return (round(float(1 - ((ly - lp) ** 2).sum() / ((ly - ly.mean()) ** 2).sum()), 4),
            round(float(np.median(np.abs(p / y - 1)) * 100), 2))


def main():
    rows = []
    for s in SEEDS:
        b = pd.read_csv(WT / f"models/candidates/cvrow_v18_s{s}/oof_preds_riyadh.csv", encoding="utf-8-sig")
        p = pd.read_csv(WT / f"models/candidates/cvrow_P_s{s}/oof_preds_riyadh.csv", encoding="utf-8-sig")
        assert (b[KEY].values == p[KEY].values).all() and np.allclose(b.y_true_psqm, p.y_true_psqm)
        pl = (b.is_residential_plot == 1).to_numpy()
        y = b.y_true_psqm.to_numpy()
        h = np.where(pl, p.y_pred_honest_psqm, b.y_pred_honest_psqm)
        r = {"seed": s}
        for name, pred in (("v18", b.y_pred_honest_psqm.to_numpy()), ("hybrid", h)):
            r[f"{name}_r2"], r[f"{name}_medape"] = stats(y, pred)
            for t, m in (("apt", (b.is_apartment == 1).to_numpy()), ("plot", pl)):
                r[f"{name}_{t}_medape"] = stats(y[m], pred[m])[1]
        rows.append(r)
    res = pd.DataFrame(rows).set_index("seed")
    print(res.T.to_string())
    print(res.mean().round(2).to_string())
    acc_p = WT / "data/processed/riyadh_accuracy.json"
    acc = json.loads(acc_p.read_text(encoding="utf-8"))
    acc["cv_unseen_district"] = {
        "r2": round(float(res.hybrid_r2.mean()), 4), "medape_pct": round(float(res.hybrid_medape.mean()), 2),
        "seeds": {str(s): float(res.loc[s, "hybrid_medape"]) for s in SEEDS},
        "by_type": {"apartment": round(float(res.hybrid_apt_medape.mean()), 2), "residential_plot": round(float(res.hybrid_plot_medape.mean()), 2)},
        "v18": {"r2": round(float(res.v18_r2.mean()), 4), "medape_pct": round(float(res.v18_medape.mean()), 2)},
        "what": "hybrid: plots from the plots model, other rows from v18; 5-fold GroupKFold by district, district "
                "target stats from the training folds only; the district's own earlier prices (lags) stay, so this is a "
                "district with known price history (L-43); 3-seed mean"}
    acc_p.write_text(json.dumps(acc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
