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
# The 4 Hz sweep ran as parallel processes (tasks/run_sweep_4hz_parallel.sh),
# each writing phase5_sweep_4hz_<part>.csv. Combine them here.
parts4 = sorted(p for p in os.listdir(AUD) if re.fullmatch(r"phase5_sweep_4hz_.+\.csv", p))
if parts4:
    s4 = pd.concat([pd.read_csv(os.path.join(AUD, p)) for p in parts4], ignore_index=True)
    s4 = s4.drop_duplicates(["seed", "episodes", "arm"], keep="last")
    s4.sort_values(["seed", "episodes", "arm"]).to_csv(
        os.path.join(AUD, "phase5_sweep_4hz.csv"), index=False)
else:
    s4 = csv("phase5_sweep_4hz.csv")
NOT_RUN = "---"


N_SEEDS = 3


def cell(s, n, arm):
    """Mean and seed range of one cell. A cell counts only once every seed has
    finished, so a half-finished parallel run never enters the table."""
    if s is None:
        return None, None
    x = s[(s.episodes == n) & (s.arm == arm)]["AUC"]
    return (x.mean(), x.max() - x.min()) if len(x) >= N_SEEDS else (None, None)


ssl, ranges, gains = [], [], {1: {}, 4: {}}
for n in (25, 50, 100, 138):
    parts = ["All" if n == 138 else str(n)]
    for s, hz in ((s1, 1), (s4, 4)):
        for arm in ("probe", "finetune", "scratch"):
            m, rg = cell(s, n, arm)
            # a cell that the run never attempted is shown as not run, a
            # missing input file as pending
            parts.append(NOT_RUN if (m is None and s is not None) else f(m))
            if rg is not None:
                ranges.append(rg)
        fm, _ = cell(s, n, "finetune")
        sm, _ = cell(s, n, "scratch")
        pm, _ = cell(s, n, "probe")
        if sm is not None and fm is not None:
            gains[hz][n] = (fm - sm, pm - sm)
    ssl.append(" & ".join(parts) + r" \\")
M["SSLRows"] = "\n".join(ssl)
if ranges:
    M["SweepMaxRange"] = f(max(ranges))
allg = [g for hz in gains for v in gains[hz].values() for g in v]
if allg:
    M["SweepBestGain"] = f"{max(allg):.3f}"
for hz, tag in ((1, "One"), (4, "Four")):
    if gains[hz]:
        ft = [v[0] for v in gains[hz].values()]
        pr_ = [v[1] for v in gains[hz].values()]
        M[f"Gain{tag}FtLo"], M[f"Gain{tag}FtHi"] = f(min(ft)), f(max(ft))
        M[f"Gain{tag}PrLo"], M[f"Gain{tag}PrHi"] = f(min(pr_)), f(max(pr_))
# Sentences about the 4 Hz fine-tuned runs, written from whatever has finished.
done4 = sorted(gains[4])
if done4 == [25, 138]:
    M["FourHzFtWhere"] = "at the two ends of the range, 25 episodes and all of them"
elif done4:
    M["FourHzFtWhere"] = " and ".join("with all episodes" if n == 138 else f"at {n} episodes"
                                      for n in done4)
if done4:
    ft = [gains[4][n][0] for n in done4]
    pr_ = [gains[4][n][1] for n in done4]

    def span(v):
        return f"${v[0]:.3f}$" if len(v) == 1 else f"${min(v):.3f}$ to ${max(v):.3f}$"
    spread1 = max(ranges) if ranges else 0.04
    small = max(abs(g) for g in ft + pr_) <= spread1
    M["FourHzResult"] = (
        f"At 4 Hz the fine-tuned network differed from the untrained one by {span(ft)} "
        f"and the probe by {span(pr_)}, "
        + ("so the extra detail in the native signal did not change the picture."
           if small else
           r"\PEND{larger than repeated runs differ: abstract, discussion and "
           r"conclusion must be revised}."))
    M["FourHzFigure"] = "No, at 1 Hz or 4 Hz" if small else "Not at 1 Hz; see text at 4 Hz"
else:
    M["FourHzFtWhere"] = "at 25 episodes and with all of them"
    M["FourHzResult"] = r"\PEND{4 Hz fine-tuned runs still running.}"
    M["FourHzFigure"] = r"\PEND{pending}"

for s, tag in ((s1, "One"), (s4, "Four")):
    if s is not None:
        g = s.groupby(["episodes", "arm"]).AUC.mean()
        M[f"Sweep{tag}Lo"] = f(g.min())
        M[f"Sweep{tag}Hi"] = f(g.max())
        M[f"Sweep{tag}Seeds"] = str(s.seed.nunique())
        sc = s[s.arm == "scratch"].groupby("episodes").AUC
        M[f"Scratch{tag}Spread"] = f((sc.max() - sc.min()).max())

# ---- 4 Hz pretraining facts ---------------------------------------------
pr = csv("phase4_subject_probe_4hz.csv")
if pr is not None:
    a, c = float(pr.probe_accuracy.iloc[0]), float(pr.chance.iloc[0])
    M.update(FourHzProbe=f"{100 * a:.1f}", FourHzLift=f"{a / c:.1f}")
for name, hz, tag in (("pretrain_index.parquet", 1, "OneHzHours"),
                      ("pretrain_index_4hz.parquet", 4, "FourHzHours")):
    p = os.path.join(DER, name)
    if os.path.exists(p):
        M[tag] = comma(round(pd.read_parquet(p).n.sum() / hz / 3600))
ep1 = log_int("2_sweep_1hz.log", r"episodes represented: (\d+)")
ep4 = log_int("5_sweep_4hz_probe.log", r"episodes represented: (\d+)")
if ep1:
    M["EpisodesOne"] = str(ep1)
if ep4:
    M["EpisodesFour"] = str(ep4)
w4 = log_int("4_pretrain_4hz.log", r"windows ([\d,]+) of 480")
if w4:
    M["FourHzWindows"] = comma(w4)
mis = log_int("2_sweep_1hz.log", r"row position differs from their time: ([\d,]+)")
gap = log_int("2_sweep_1hz.log", r"cross a removed gap:\s+([\d,]+)")
if mis is not None:
    M["Misplaced"] = comma(mis)
if gap is not None:
    M["GapDropped"] = comma(gap)

# ---- power: what the 138-episode design could detect ----------------------
# Smallest episode recall, against the baseline's, that a two-sided test at
# 5% detects with 80% power on 138 episodes per arm (unpaired, conservative),
# and the exact binomial interval around the baseline's recall.
from scipy import stats
N_EP, BASE_REC = 138, 0.1063
for p2 in np.arange(BASE_REC, 1, 0.001):
    pbar = (BASE_REC + p2) / 2
    se0 = np.sqrt(2 * pbar * (1 - pbar) / N_EP)
    se1 = np.sqrt(BASE_REC * (1 - BASE_REC) / N_EP + p2 * (1 - p2) / N_EP)
    if se1 > 0 and stats.norm.cdf((p2 - BASE_REC - 1.96 * se0) / se1) >= 0.8:
        M["PowerRecall"] = f"{100 * p2:.1f}"
        break
ci = stats.binomtest(round(BASE_REC * N_EP), N_EP).proportion_ci()
M["RecallCILo"], M["RecallCIHi"] = f"{100 * ci.low:.1f}", f"{100 * ci.high:.1f}"

lines = [r"% generated by tasks/make_paper_numbers.py; do not edit by hand",
         r"\providecommand{\PEND}[1]{\textcolor{red}{#1}}"]
names = ["PermN", "PermMean", "PermSd", "PermMax", "PermFloor", "PermSDs", "PUbestRecall",
         "PUtunedAUClo", "PUtunedAUChi", "PUtunedReclo", "PUtunedRechi", "PUmedianEpochs",
         "SweepMaxRange", "SweepBestGain", "SweepOneLo", "SweepOneHi", "SweepOneSeeds",
         "SweepFourLo", "SweepFourHi", "SweepFourSeeds", "FourHzProbe", "FourHzLift",
         "FourHzHours", "FourHzWindows", "Misplaced", "GapDropped", "PURows", "SSLRows",
         "OneHzHours", "EpisodesOne", "EpisodesFour", "GainOneFtLo", "GainOneFtHi",
         "GainOnePrLo", "GainOnePrHi", "GainFourFtLo", "GainFourFtHi", "GainFourPrLo",
         "GainFourPrHi", "ScratchOneSpread", "ScratchFourSpread", "PowerRecall",
         "RecallCILo", "RecallCIHi", "FourHzFtWhere", "FourHzResult", "FourHzFigure"]
for k in names:
    lines.append(f"\\newcommand{{\\{k}}}{{{M.get(k, P)}}}")
open(os.path.join(PAPER, "numbers_cr.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("macros filled:", sum(k in M for k in names), "of", len(names))
print("still pending:", sorted(set(pending)) or "none")
