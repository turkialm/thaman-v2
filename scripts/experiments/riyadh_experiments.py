"""
Riyadh Phase 2 experiment runner: one change per config, 3 seeds each, identical 2026 holdout.

    python scripts/experiments/riyadh_experiments.py base leakfix typedtmpl ...
    python scripts/experiments/riyadh_experiments.py --report

A config is a comma list of EXP flags for training/train_riyadh_stack.py ("base" = none), optionally
with env overrides after a colon:  ebshrink:EB_K=10.  Each run writes models/candidates/exp_<cfg>_s<seed>/
and appends one row to docs/EXPERIMENTS.csv (holdout + out-of-fold MedAPE, R², MAE, IAAO median
ratio / COD / PRD, per type). Decisions: a config is accepted only if its mean holdout MedAPE over the
3 seeds beats the baseline's by more than the seed spread AND its out-of-fold MedAPE does not get worse.
"""
from __future__ import annotations

import csv
import os
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "docs" / "EXPERIMENTS.csv"
SEEDS = (42, 7, 2026)
COLS = ["date", "city", "config", "seed", "hold_medape", "hold_r2", "hold_mae", "oof_medape",
        "median_ratio", "cod", "prd", "apt_medape", "plot_medape", "bldg_medape", "n_hold", "status", "note"]
TYPES = {"apt": "is_apartment", "plot": "is_residential_plot", "bldg": "is_building"}


def stats(df: pd.DataFrame) -> dict:
    y, p = df.y_true_psqm.to_numpy(float), df.y_pred_psqm.to_numpy(float)
    ape = np.abs(p - y) / y * 100
    r = p / y
    med = float(np.median(r))
    ly, lp = np.log(y), np.log(p)
    out = {"medape": float(np.median(ape)), "r2": float(1 - ((ly - lp) ** 2).sum() / ((ly - ly.mean()) ** 2).sum()),
           "mae": float(np.mean(np.abs(p - y))), "median_ratio": med,
           "cod": float(100 * np.mean(np.abs(r - med)) / med), "prd": float(np.mean(r) / (p.sum() / y.sum()))}
    for k, c in TYPES.items():
        m = df[c] == 1
        out[f"{k}_medape"] = float(np.median(ape[m])) if m.any() else float("nan")
    return out


def run(cfg: str, seed: int) -> dict:
    flags, _, extra = cfg.partition(":")
    env = dict(os.environ, SEED=str(seed), EXP="" if flags == "base" else flags,
               CAND_DIR=f"exp_{cfg.replace(',', '+').replace(':', '_').replace('=', '')}_s{seed}")
    for kv in filter(None, extra.split(";")):
        k, v = kv.split("=")
        env[k] = v
    d = ROOT / "models" / "candidates" / env["CAND_DIR"]
    r = subprocess.run([sys.executable, "training/train_riyadh_stack.py"], cwd=ROOT, env=env,
                       capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{cfg} seed {seed} failed:\n{r.stderr[-3000:]}")
    h = stats(pd.read_csv(d / "holdout_preds_riyadh.csv", encoding="utf-8-sig"))
    o = stats(pd.read_csv(d / "oof_preds_riyadh.csv", encoding="utf-8-sig"))
    row = {"date": date.today().isoformat(), "city": "riyadh", "config": cfg, "seed": seed,
           "hold_medape": h["medape"], "hold_r2": h["r2"], "hold_mae": h["mae"], "oof_medape": o["medape"],
           "median_ratio": h["median_ratio"], "cod": h["cod"], "prd": h["prd"],
           "apt_medape": h["apt_medape"], "plot_medape": h["plot_medape"], "bldg_medape": h["bldg_medape"],
           "n_hold": len(pd.read_csv(d / "holdout_preds_riyadh.csv")), "status": "run", "note": ""}
    new = not LOG.exists()
    with open(LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLS)
        if new:
            w.writeheader()
        w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    print(f"  {cfg:28} seed {seed:5}  hold {h['medape']:6.2f}%  oof {o['medape']:5.2f}%  R² {h['r2']:.4f}", flush=True)
    return row


def report() -> None:
    df = pd.read_csv(LOG)
    df = df[df.city == "riyadh"].drop_duplicates(["config", "seed"], keep="last")
    g = df.groupby("config").agg(n=("seed", "size"), hold=("hold_medape", "mean"), hold_sd=("hold_medape", "std"),
                                 oof=("oof_medape", "mean"), r2=("hold_r2", "mean"), ratio=("median_ratio", "mean"),
                                 cod=("cod", "mean"), prd=("prd", "mean"), apt=("apt_medape", "mean"),
                                 plot=("plot_medape", "mean"), bldg=("bldg_medape", "mean"))
    print(g.round(2).sort_values("hold").to_string())


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--report"]:
        report()
    else:
        for cfg in args:
            for s in SEEDS:
                run(cfg, s)
        report()
