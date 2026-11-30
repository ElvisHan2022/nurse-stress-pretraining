"""Write the camera-ready numbers and tables for paper/ straight from the
result files, so no rerun figure is typed by hand.

Outputs
  paper/numbers_cr.tex   \newcommand macros used in the text, including
                         \PURows and \SSLRows, the bodies of the two tables
Missing inputs produce visible placeholders (\PEND{...}) instead of failing.
"""
from __future__ import annotations

import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUD = os.path.join(ROOT, "reports", "audit")
LOGS = os.path.join(ROOT, "reports", "camera_ready_logs")
DER = os.path.join(ROOT, "derived")
PAPER = os.path.join(ROOT, "paper")
P = r"\PEND{?}"
pending = []


def csv(name):
    p = os.path.join(AUD, name)
    if os.path.exists(p):
        return pd.read_csv(p)
    pending.append(name)
    return None


def log_int(name, pattern):
    p = os.path.join(LOGS, name)
    if not os.path.exists(p):
        pending.append(name)
        return None
    m = re.search(pattern, open(p, encoding="utf-8", errors="replace").read())
    return int(m.group(1).replace(",", "")) if m else None


def f(x, nd=3):
    return P if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def comma(x):
    return P if x is None else f"{x:,}".replace(",", "{,}")


M = {}

# ---- permutation null ---------------------------------------------------
d = csv("phase3_permutation_null.csv")
if d is not None:
    v = d["null_auc"].values
    M.update(PermN=str(len(v)), PermMean=f(v.mean(), 4), PermSd=f(v.std(ddof=1), 4),
             PermMax=f(v.max(), 4), PermFloor=f(1 / (len(v) + 1), 3),
             PermSDs=f"{(0.7654 - v.mean()) / v.std(ddof=1):.0f}")

# ---- tuned PU -----------------------------------------------------------
u = csv("phase3_pu_naive.csv")
t = csv("phase3_pu_tuned.csv")
rows = []
rows.append(r"Curated calm group (baseline) & --- & \textbf{0.765} & \textbf{0.106} & --- & --- \\")
if u is not None:
    nv = u[u.model.str.contains("naive")].iloc[0]
    rows.append(f"All unlabelled called calm & --- & {nv.AUC:.3f} & {nv['EVENT recall']:.3f} & --- & --- \\\\")
    for _, r in u[u.model.str.contains("nnPU")].iterrows():
        pi = float(r.pi)
        tr = None if t is None else t[np.isclose(t.pi.astype(float), pi)]
        ta = P if tr is None or tr.empty else f"{tr.AUC.iloc[0]:.3f}"
        te = P if tr is None or tr.empty else f"{tr['EVENT recall'].iloc[0]:.3f}"
        rows.append(f"Positive-unlabelled & {pi:.2f} & {r.AUC:.3f} & {r['EVENT recall']:.3f} & {ta} & {te} \\\\")
M["PURows"] = "\n".join(rows)
if t is not None:
    alt = [float(nv["EVENT recall"])] + list(u[u.model.str.contains("nnPU")]["EVENT recall"]) \
        + list(t["EVENT recall"])
    M.update(PUbestRecall=f(max(alt)), PUtunedAUClo=f(t.AUC.min()), PUtunedAUChi=f(t.AUC.max()),
             PUtunedReclo=f(t["EVENT recall"].min()), PUtunedRechi=f(t["EVENT recall"].max()))
picks = csv("phase3_pu_tuned_picks.csv")
if picks is not None:
    M["PUmedianEpochs"] = f"{picks.epochs.median():.0f}"

# ---- label-efficiency sweeps --------------------------------------------
s1 = csv("phase5_sweep.csv")
s4 = csv("phase5_sweep_4hz.csv")


def cell(s, n, arm):
    if s is None:
        return None, None
    x = s[(s.episodes == n) & (s.arm == arm)]["AUC"]
    return (x.mean(), x.max() - x.min()) if len(x) else (None, None)


ssl, ranges, diffs = [], [], []
for n in (25, 50, 100, 138):
    parts = [str(n)]
    for s in (s1, s4):
        for arm in ("probe", "finetune", "scratch"):
            m, rg = cell(s, n, arm)
            parts.append(f(m))
            if rg is not None:
                ranges.append(rg)
        pm, _ = cell(s, n, "probe")
        sm, _ = cell(s, n, "scratch")
        fm, _ = cell(s, n, "finetune")
        if pm is not None and sm is not None:
            diffs.append(max(pm, fm) - sm)
    ssl.append(" & ".join(parts) + r" \\")
M["SSLRows"] = "\n".join(ssl)
if ranges:
    M["SweepMaxRange"] = f(max(ranges))
if diffs:
    M["SweepBestGain"] = f"{max(diffs):+.3f}"
for s, tag in ((s1, "One"), (s4, "Four")):
    if s is not None:
        g = s.groupby(["episodes", "arm"]).AUC.mean()
        M[f"Sweep{tag}Lo"] = f(g.min())
        M[f"Sweep{tag}Hi"] = f(g.max())
        M[f"Sweep{tag}Seeds"] = str(s.seed.nunique())

# ---- 4 Hz pretraining facts ---------------------------------------------
pr = csv("phase4_subject_probe_4hz.csv")
if pr is not None:
    a, c = float(pr.probe_accuracy.iloc[0]), float(pr.chance.iloc[0])
    M.update(FourHzProbe=f"{100 * a:.1f}", FourHzLift=f"{a / c:.1f}")
idx4 = os.path.join(DER, "pretrain_index_4hz.parquet")
if os.path.exists(idx4):
    M["FourHzHours"] = comma(round(pd.read_parquet(idx4).n.sum() / 4 / 3600))
w4 = log_int("4_pretrain_4hz.log", r"windows ([\d,]+) of 480")
if w4:
    M["FourHzWindows"] = comma(w4)
mis = log_int("2_sweep_1hz.log", r"row position differs from their time: ([\d,]+)")
gap = log_int("2_sweep_1hz.log", r"cross a removed gap:\s+([\d,]+)")
if mis is not None:
    M["Misplaced"] = comma(mis)
if gap is not None:
    M["GapDropped"] = comma(gap)

lines = [r"% generated by tasks/make_paper_numbers.py; do not edit by hand",
         r"\providecommand{\PEND}[1]{\textcolor{red}{#1}}"]
names = ["PermN", "PermMean", "PermSd", "PermMax", "PermFloor", "PermSDs", "PUbestRecall",
         "PUtunedAUClo", "PUtunedAUChi", "PUtunedReclo", "PUtunedRechi", "PUmedianEpochs",
         "SweepMaxRange", "SweepBestGain", "SweepOneLo", "SweepOneHi", "SweepOneSeeds",
         "SweepFourLo", "SweepFourHi", "SweepFourSeeds", "FourHzProbe", "FourHzLift",
         "FourHzHours", "FourHzWindows", "Misplaced", "GapDropped", "PURows", "SSLRows"]
for k in names:
    lines.append(f"\\newcommand{{\\{k}}}{{{M.get(k, P)}}}")
open(os.path.join(PAPER, "numbers_cr.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("macros filled:", sum(k in M for k in names), "of", len(names))
print("still pending:", sorted(set(pending)) or "none")
