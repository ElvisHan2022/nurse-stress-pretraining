"""PHASE 5 - Fine-tuning, and the label-efficiency sweep.

The sweep is the deliverable, not the head-to-head score. At 138 episodes a
pretrained encoder beating hand-crafted features outright is unlikely, and a
single number at full label count would not tell us why. The informative
question is whether pretraining reaches a given level with FEWER episodes.

  separation at low counts that closes by 138  -> pretraining buys label
                                                  efficiency, and the crossover
                                                  tells the next study how many
                                                  labels it needs
  no separation anywhere                       -> a reportable negative about
                                                  self-supervision at this scale

Both answers speak directly to the paper's question, which is whether the
constraint is the labels or the representation.

Three arms on identical folds and identical windows:
  1. linear probe on frozen pretrained embeddings
  2. full fine-tune, encoder at one tenth the head's learning rate
  3. the same architecture from random initialisation, which is the control
     that isolates what pretraining contributed as opposed to the architecture

Everything here is TRANSDUCTIVE: the encoder saw all participants during
pretraining.

Camera-ready changes:
  NS_HZ    sampling rate of encoder and windows (1 or 4), default 1
  NS_SEEDS comma-separated seeds; each seed redraws the sampled episodes and
           the network initialisation, so every cell gets repeated runs
  Windows are now cut by timestamp. The first version cut them by row
  position after non-wear rows had been removed, which misplaces any window
  that follows a removed gap in its session; the count is printed.
Results go to reports/audit/phase5_sweep{suffix}.csv; the original
phase5_label_efficiency.csv is left as reported in the submitted paper.
"""
from __future__ import annotations

import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# Thread count for the CPU run. Small networks run slower when PyTorch spreads
# them over every core, so the camera-ready script sets this per step.
if os.environ.get("NS_THREADS"):
    torch.set_num_threads(int(os.environ["NS_THREADS"]))
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audit_common import (DERIVED, OUT, read_e4_header, session_dirs, banner,
                          causal_z_safe)
from phase4_pretrain import Encoder, WIN, LATENT, N_CH, HZ, SUFFIX
from phase4_corpus import build_session, CHANNELS

EPISODE_GRID = [25, 50, 100, 138]
FT_EPOCHS = 25
SEED = 0
SEEDS = [int(s) for s in os.environ.get("NS_SEEDS", "0").split(",")]
# Optional filters so the sweep can be split across parallel processes.
# Episode draws are made for every grid size regardless of the filter, so a
# filtered run uses exactly the episodes a full run would.
ARMS = os.environ.get("NS_ARMS", "probe,finetune,scratch").split(",")
EPISODES_RUN = [int(e) for e in os.environ.get(
    "NS_EPISODES", ",".join(map(str, EPISODE_GRID))).split(",")]
TAG = os.environ.get("NS_TAG", "")
EVENT_FIRE_FRAC = 0.50
FA_PER_HOUR = 1.0
WINDOW_S = 120


class Head(nn.Module):
    def __init__(self, latent=LATENT):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(latent, 32), nn.ReLU(),
                                nn.Dropout(0.3), nn.Linear(32, 1))

    def forward(self, z):
        return self.fc(z.mean(dim=2)).squeeze(-1)


def build_labelled_windows():
    """Raw 120 s x 5 channel tensors for the labelled cohort, keyed to the
    frozen label table so folds match Phase 3 exactly."""
    cache = os.path.join(DERIVED, f"phase5_windows{SUFFIX}_ts.npz")
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        return d["X"], pd.DataFrame(d["meta"], columns=d["cols"])

    L = pd.read_parquet(os.path.join(DERIVED, "labels_seed0.parquet"))
    W = pd.read_parquet(os.path.join(DERIVED, "windows.parquet"))
    W["start_utc"] = pd.to_datetime(W.start_utc, utc=True)
    L = L.merge(W[["subject", "session", "w", "start_utc"]],
                on=["subject", "session", "w"], how="left")
    paths = {os.path.basename(d): d for d in session_dirs()}

    need = sorted(L.session.unique())
    print(f"  reading {len(need)} sessions at {HZ} Hz...")
    sess_cache = {}
    t0 = time.time()
    for i, s in enumerate(need):
        if i and i % 50 == 0:
            print(f"    {i}/{len(need)} ({time.time()-t0:.0f}s)")
        sd = paths.get(s)
        if sd is None:
            continue
        try:
            sess_cache[s] = build_session(sd)
        except Exception:
            pass

    step = pd.Timedelta(seconds=1 / HZ)
    rows, X = [], []
    n_shifted = n_gap = 0
    for r in L.itertuples():
        d = sess_cache.get(r.session)
        if d is None:
            continue
        # cut by time, not by row: non-wear rows were removed in build_session
        lo = int(d.index.searchsorted(r.start_utc - step / 2))
        if lo != r.w * WINDOW_S * HZ:
            n_shifted += 1
        if lo + WIN > len(d):
            continue
        span = d.index[lo + WIN - 1] - d.index[lo]
        if abs((d.index[lo] - r.start_utc).total_seconds()) > 1 / HZ or \
                abs(span.total_seconds() - (WIN - 1) / HZ) > 1e-6:
            n_gap += 1                       # window crosses a removed gap
            continue
        blk = d.values[lo:lo + WIN]
        if np.isnan(blk).any():
            continue
        X.append(blk)
        rows.append((r.subject, r.session, r.w, r.label))
    print(f"  windows whose row position differs from their time: {n_shifted:,} "
          f"of {len(L):,}")
    print(f"  windows dropped because they cross a removed gap:   {n_gap:,}")
    X = np.stack(X).astype(np.float32)
    M = pd.DataFrame(rows, columns=["subject", "session", "w", "label"])

    # attach event ids so episode-level recall matches Phase 3
    EV = pd.read_parquet(os.path.join(DERIVED, "events.parquet"))
    W["end_utc"] = pd.to_datetime(W.end_utc, utc=True)
    W["event_id"] = -1
    for i, e in EV.iterrows():
        ov = ((np.minimum(W.end_utc, e.end_utc)
               - np.maximum(W.start_utc, e.start_utc)).dt.total_seconds())
        W.loc[(W.subject == e.subject) & (ov >= 60), "event_id"] = i
    M = M.merge(W[["subject", "session", "w", "event_id"]],
                on=["subject", "session", "w"], how="left")
    M["event_id"] = M.event_id.fillna(-1).astype(int)

    np.savez_compressed(cache, X=X, meta=M.values, cols=np.array(M.columns))
    return X, M


def episode_recall(y, score, ev, neg_per_hour, fa=FA_PER_HOUR):
    negs = np.sort(score[y == 0])[::-1]
    if not len(negs):
        return np.nan
    k = max(int(round((fa / neg_per_hour) * len(negs))) - 1, 0)
    pred = (score >= negs[min(k, len(negs) - 1)]).astype(int)
    d = pd.DataFrame({"ev": ev, "pred": pred, "y": y})
    d = d[(d.y == 1) & (d.ev >= 0)]
    return float((d.groupby("ev").pred.mean() >= EVENT_FIRE_FRAC).mean()) \
        if len(d) else np.nan


def fit_arm(Xtr, ytr, Xte, arm, seed=SEED):
    """arm in {probe, finetune, scratch}."""
    torch.manual_seed(seed)
    enc = Encoder()
    if arm in ("probe", "finetune"):
        ck = torch.load(os.path.join(DERIVED, f"encoder{SUFFIX}.pt"), weights_only=True)
        enc.load_state_dict(ck["encoder"])

    xtr = torch.tensor(Xtr).permute(0, 2, 1)
    xte = torch.tensor(Xte).permute(0, 2, 1)

    if arm == "probe":
        enc.eval()
        with torch.no_grad():
            ztr = enc(xtr).mean(dim=2).numpy()
            zte = enc(xte).mean(dim=2).numpy()
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=3000, C=0.1,
                                               class_weight="balanced"))
        clf.fit(ztr, ytr)
        return clf.predict_proba(zte)[:, 1]

    head = Head()
    enc_lr = 1e-4 if arm == "finetune" else 1e-3
    opt = torch.optim.Adam([{"params": enc.parameters(), "lr": enc_lr},
                            {"params": head.parameters(), "lr": 1e-3}],
                           weight_decay=1e-4)
    w = torch.tensor(len(ytr) / (2 * max(ytr.sum(), 1)), dtype=torch.float32)
    lossf = nn.BCEWithLogitsLoss(pos_weight=w)
    yt = torch.tensor(ytr, dtype=torch.float32)

    enc.train(); head.train()
    for _ in range(FT_EPOCHS):
        perm = torch.randperm(len(yt))
        for i in range(0, len(yt), 128):
            b = perm[i:i + 128]
            opt.zero_grad()
            loss = lossf(head(enc(xtr[b])), yt[b])
            loss.backward()
            opt.step()
    enc.eval(); head.eval()
    with torch.no_grad():
        return torch.sigmoid(head(enc(xte))).numpy()


def main():
    banner(f"PHASE 5 - LABEL EFFICIENCY AT {HZ} Hz, SEEDS {SEEDS}")

    if not os.path.exists(os.path.join(DERIVED, f"encoder{SUFFIX}.pt")):
        print(f"\nencoder{SUFFIX}.pt not found. Run tasks/phase4_pretrain.py first.")
        return

    X, M = build_labelled_windows()
    M["label"] = M.label.astype(int)
    M["event_id"] = M.event_id.astype(int)
    print(f"\nlabelled windows {X.shape}, {M.subject.nunique()} participants, "
          f"{int(M.label.sum())} positive")

    Wall = pd.read_parquet(os.path.join(DERIVED, "windows.parquet"))
    neg_per_hour = (3600 / 120) * (1 - float(Wall.label.mean()))
    subs = np.array(sorted(M.subject.unique()))
    all_ev = sorted(M.loc[M.label == 1, "event_id"].unique())
    all_ev = [e for e in all_ev if e >= 0]
    print(f"episodes represented: {len(all_ev)}")

    rows = []
    out_csv = os.path.join(OUT, f"phase5_sweep{SUFFIX}{TAG}.csv")
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        for n_ep in EPISODE_GRID:
            keep_ev = set(all_ev) if n_ep >= len(all_ev) else \
                set(rng.choice(all_ev, size=n_ep, replace=False).tolist())
            if n_ep not in EPISODES_RUN:
                continue
            for arm in [a for a in ["probe", "finetune", "scratch"] if a in ARMS]:
                oof = np.full(len(M), np.nan)
                t0 = time.time()
                for held in subs:
                    te = (M.subject == held).values
                    tr = ~te
                    # restrict TRAINING positives to the sampled episodes
                    drop = tr & (M.label == 1).values & \
                        (~M.event_id.isin(keep_ev)).values
                    tr = tr & ~drop
                    if M.label.values[tr].sum() < 5:
                        continue
                    oof[te] = fit_arm(X[tr], M.label.values[tr], X[te], arm,
                                      seed=seed)
                    if arm != "probe":
                        print(f"    fold {held} done ({time.time()-t0:.0f}s)", flush=True)
                ok = np.isfinite(oof)
                auc = roc_auc_score(M.label.values[ok], oof[ok])
                rec = episode_recall(M.label.values[ok], oof[ok],
                                     M.event_id.values[ok], neg_per_hour)
                rows.append({"hz": HZ, "seed": seed, "episodes": n_ep, "arm": arm,
                             "AUC": round(auc, 4),
                             "episode recall": round(rec, 4),
                             "sec": round(time.time() - t0)})
                print(f"  seed {seed}  {n_ep:>3} episodes  {arm:9}  AUC {auc:.4f}  "
                      f"recall {rec:.4f}  ({time.time()-t0:.0f}s)", flush=True)
                pd.DataFrame(rows).to_csv(out_csv, index=False)   # save as we go

    R = pd.DataFrame(rows)
    R.to_csv(out_csv, index=False)
    if TAG or set(ARMS) != {"probe", "finetune", "scratch"}:
        print(f"partial run, wrote {out_csv}")
        return

    banner("LABEL-EFFICIENCY SWEEP, MEAN AND RANGE OVER SEEDS")
    for metric in ["AUC", "episode recall"]:
        g = R.groupby(["episodes", "arm"])[metric]
        tab = (g.mean().round(4).astype(str) + "  (" +
               (g.max() - g.min()).round(4).astype(str) + ")").unstack()
        print(f"\n{metric}, mean (range)")
        print(tab.to_string())

    banner("READING")
    piv = R.groupby(["episodes", "arm"])["AUC"].mean().unstack()
    sep = (piv["probe"] - piv["scratch"]).round(4)
    print(f"""
  pretrained probe minus random init, by episode count:
{sep.to_string()}

  Separation at low counts that closes by 138 means pretraining buys label
  efficiency. Flat or negative separation everywhere is a negative result
  about self-supervision at this data scale, which is the more likely outcome
  and is still worth reporting.

  Phase 3 baseline for comparison: AUC 0.7654, episode recall 0.1063.
  The encoder saw every participant during pretraining (transductive).
""")
    print(f"wrote {out_csv}")


if __name__ == "__main__":
    main()
