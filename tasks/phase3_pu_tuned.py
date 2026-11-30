"""PHASE 3.4b - nnPU with tuning (camera-ready).

The submitted paper ran nnPU once per class prior at a fixed setting: 120
full-batch epochs, learning rate 1e-3, weight decay 1e-4, no validation split.
The programme chairs asked for the arm to be tuned. This script does that with
nested leave-one-participant-out:

  outer loop   hold out one participant for testing; it is never used to
               choose anything
  inner split  hold out two of the remaining nine as a validation set
  grid         learning rate x weight decay, each trained up to MAX_EPOCHS,
               validation scored every EVAL_EVERY epochs
  refit        the best (lr, wd, epochs) refit on all nine, then scored on the
               held-out participant

The class prior pi is NOT tuned. It is not identifiable from this data, so it
stays bracketed exactly as before.

The circularity, stated plainly: scoring a validation set needs negatives, and
the only negatives available are the curated, activity-matched ones. So the
tuning steers nnPU toward the construction it is meant to be an alternative to.
That is the only way to tune it here, and the paper says so.

Writes reports/audit/phase3_pu_tuned.csv. phase3_pu_naive.csv is untouched.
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
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audit_common import DERIVED, OUT, banner
from phase3_baseline import normalise, NORMALISE, PASSTHRU, WINDOW_S
from phase3_pu import MLP, operating_point, PI_GRID, BASELINE_SEED_RANGE

LRS = [3e-3, 1e-3, 3e-4]
WDS = [1e-4, 1e-3, 1e-2]
MAX_EPOCHS = 400
EVAL_EVERY = 10
N_VAL = 2
SEED = 0


def nnpu_train(Xp, Xu, pi, lr, wd, epochs, seed=SEED, val=None):
    """Same objective as phase3_pu.nnpu_fit. With val=(Xv, yv) it returns the
    validation AUC curve as well, scored every EVAL_EVERY epochs."""
    torch.manual_seed(seed)
    m = MLP(Xp.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    xp = torch.tensor(Xp, dtype=torch.float32)
    xu = torch.tensor(Xu, dtype=torch.float32)
    sig = nn.functional.softplus
    curve = []
    for ep in range(1, epochs + 1):
        m.train()
        opt.zero_grad()
        gp, gu = m(xp), m(xu)
        neg_risk = sig(gu).mean() - pi * sig(gp).mean()
        loss = pi * sig(-gp).mean() + neg_risk if neg_risk >= 0 else -neg_risk
        loss.backward()
        opt.step()
        if val is not None and ep % EVAL_EVERY == 0:
            m.eval()
            with torch.no_grad():
                s = m(torch.tensor(val[0], dtype=torch.float32)).numpy()
            curve.append((ep, roc_auc_score(val[1], s)))
    m.eval()
    return m, curve


def main():
    banner("PHASE 3.4b - nnPU, TUNED WITH NESTED LEAVE-ONE-PARTICIPANT-OUT")

    F = normalise(pd.read_parquet(os.path.join(DERIVED, "features.parquet")))
    W = pd.read_parquet(os.path.join(DERIVED, "windows.parquet"))
    EV = pd.read_parquet(os.path.join(DERIVED, "events.parquet"))
    A = pd.read_parquet(os.path.join(OUT, "a8_windows_eligible.parquet"))
    C = pd.read_parquet(os.path.join(DERIVED, "labels_seed0.parquet"))
    FEATS = [c + "_z" for c in NORMALISE] + PASSTHRU

    W["start_utc"] = pd.to_datetime(W.start_utc, utc=True)
    W["end_utc"] = pd.to_datetime(W.end_utc, utc=True)
    W["event_id"] = -1
    for i, r in EV.iterrows():
        ov = ((np.minimum(W.end_utc, r.end_utc)
               - np.maximum(W.start_utc, r.start_utc)).dt.total_seconds())
        W.loc[(W.subject == r.subject) & (ov >= WINDOW_S * .5), "event_id"] = i
    W = W.merge(A[["subject", "session", "w", "eligible_neg"]],
                on=["subject", "session", "w"], how="left")
    W["eligible_neg"] = W.eligible_neg.fillna(False) & (W.label == 0)
    cur = C[C.label == 0][["subject", "session", "w"]].assign(curated_neg=True)
    W = W.merge(cur, on=["subject", "session", "w"], how="left")
    W["curated_neg"] = W.curated_neg.fillna(False)

    true_prev = float(W.label.mean())
    neg_per_hour = (3600 / WINDOW_S) * (1 - true_prev)
    FULL = W.merge(F.drop(columns=["label"]), on=["subject", "session", "w"],
                   how="left")
    subs = np.array(sorted(FULL.subject.unique()))
    y_all = FULL.label.values.astype(int)
    X_all = FULL[FEATS].to_numpy(dtype=float)
    print(f"\n{len(subs)} participants, grid {len(LRS)} lr x {len(WDS)} wd, "
          f"up to {MAX_EPOCHS} epochs, validated every {EVAL_EVERY}")
    print("validation negatives = curated calm windows (the stated circularity)\n")

    rows, picks = [], []
    t0 = time.time()
    for pi in PI_GRID:
        oof = np.full(len(FULL), np.nan)
        for held in subs:
            train_subs = [s for s in subs if s != held]
            rng = np.random.default_rng(SEED + int(np.flatnonzero(subs == held)[0]))
            val_subs = set(rng.choice(train_subs, size=N_VAL, replace=False))
            fit_subs = [s for s in train_subs if s not in val_subs]

            def pools(sub_list):
                m = FULL.subject.isin(sub_list).values
                return (X_all[m & (y_all == 1)],
                        X_all[m & FULL.eligible_neg.values])

            Xp_f, Xu_f = pools(fit_subs)
            vm = FULL.subject.isin(val_subs).values
            vmask = vm & ((y_all == 1) | FULL.curated_neg.values)
            sc = StandardScaler().fit(np.vstack([Xp_f, Xu_f]))
            Xv = np.nan_to_num(sc.transform(X_all[vmask]))
            yv = y_all[vmask]

            best = (-1.0, None)
            for lr in LRS:
                for wd in WDS:
                    _, curve = nnpu_train(np.nan_to_num(sc.transform(Xp_f)),
                                          np.nan_to_num(sc.transform(Xu_f)),
                                          pi, lr, wd, MAX_EPOCHS, val=(Xv, yv))
                    ep, auc = max(curve, key=lambda c: c[1])
                    if auc > best[0]:
                        best = (auc, (lr, wd, ep))
            lr, wd, ep = best[1]
            picks.append({"pi": pi, "held_out": held, "lr": lr, "wd": wd,
                          "epochs": ep, "val_AUC": round(best[0], 4)})

            Xp, Xu = pools(train_subs)
            sc = StandardScaler().fit(np.vstack([Xp, Xu]))
            mdl, _ = nnpu_train(np.nan_to_num(sc.transform(Xp)),
                                np.nan_to_num(sc.transform(Xu)), pi, lr, wd, ep)
            te = (FULL.subject == held).values
            with torch.no_grad():
                oof[te] = mdl(torch.tensor(np.nan_to_num(sc.transform(X_all[te])),
                                           dtype=torch.float32)).numpy()
        ok = np.isfinite(oof)
        fpr, wr, er = operating_point(y_all, oof, ok, FULL.event_id.values,
                                      neg_per_hour)
        rows.append({"model": "3.4b nnPU tuned", "pi": pi,
                     "AUC": round(roc_auc_score(y_all[ok], oof[ok]), 4),
                     "PR-AUC": round(average_precision_score(y_all[ok], oof[ok]), 4),
                     "FPR": round(fpr, 4), "window recall": round(wr, 4),
                     "EVENT recall": round(er, 4)})
        print(f"  pi={pi:<5} AUC {rows[-1]['AUC']:.4f}   EVENT recall "
              f"{rows[-1]['EVENT recall']:.4f}   ({time.time()-t0:.0f}s)", flush=True)

    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(OUT, "phase3_pu_tuned.csv"), index=False)
    P = pd.DataFrame(picks)
    P.to_csv(os.path.join(OUT, "phase3_pu_tuned_picks.csv"), index=False)

    banner("THE SAME GATE, APPLIED TO THE TUNED ARM")
    base_er = 0.1063
    print(R.to_string(index=False))
    best = R.loc[R["EVENT recall"].idxmax()]
    delta = best["EVENT recall"] - base_er
    print(f"\n  best tuned arm pi={best['pi']}: event recall "
          f"{best['EVENT recall']:.4f}, delta vs baseline {delta:+.4f}, "
          f"threshold {BASELINE_SEED_RANGE:.4f}")
    print(f"  {'CLEARS' if delta > BASELINE_SEED_RANGE else 'DOES NOT CLEAR'} the gate")
    print("\nchosen settings, most common:")
    print(P.groupby(["lr", "wd"]).size().sort_values(ascending=False).head(5).to_string())
    print(f"median chosen epochs {P.epochs.median():.0f}")


if __name__ == "__main__":
    main()
