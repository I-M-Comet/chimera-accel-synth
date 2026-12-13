"""The reduced model: per sensor, the terms kept (turn T, twist P), refitted; LOSO R2 and the gains."""
import os, sys
import numpy as np
from paths import DATA, RESULTS, CACHE, ARTIC  # noqa: F401
from windows import *  # noqa: F401,F403
projx = z["projx"]
KEEP = {0: (["jaw", "lipProt"], ["jaw", "lipAp", "lipWidth"]),
        1: ([], ["jaw", "lipProt", "lipWidth"]),
        2: (["jaw", "lipAp", "lipWidth"], ["lipAp", "lipProt", "lipWidth"])}
def des(s, idx, null=False):
    T, P = KEEP[s]; X, Y = [], []
    for i in idx:
        if not ok[i, s]: continue
        m, r = W[i]
        if null:
            r2 = W[partner[i]][1]; u = np.linspace(0, len(r2) - 1, len(m))
            r = np.stack([np.interp(u, np.arange(len(r2)), r2[:, c]) for c in range(r2.shape[1])], 1)
        for d in range(2):
            X.append(np.hstack([np.stack([r[:, cols.index(n)] * proj[i, s, d] for n in T], 1) if T else np.zeros((len(m), 0)),
                                np.stack([r[:, cols.index(n)] * projx[i, s, d] for n in P], 1)]))
            Y.append(m[:, s, d])
    return np.vstack(X), np.concatenate(Y)
JAW_DEG = -6.38  # phi per unit jaw (deg)
for s in range(3):
    idx = np.arange(len(lens)); Xa, Ya = des(s, idx); g, *_ = np.linalg.lstsq(Xa, Ya, rcond=None)
    res = []
    for null in (False, True):
        num = den = 0.0
        for sj in np.unique(subj):
            Xt, Yt = des(s, idx[subj != sj], null); gt, *_ = np.linalg.lstsq(Xt, Yt, rcond=None)
            Xe, Ye = des(s, idx[subj == sj], null); num += ((Ye - Xe @ gt) ** 2).sum(); den += (Ye ** 2).sum()
        res.append(1 - num / den)
    T, P = KEEP[s]
    lab = [f"turn.{n}" for n in T] + [f"twist.{n}" for n in P]
    txt = ", ".join(f"{l} {v:+.2f}" + (f" (= {v / JAW_DEG:+.2f} phi)" if l.endswith("jaw") else "") for l, v in zip(lab, g))
    print(f"S{s+1}: LOSO R2 {res[0]:.3f} (null {res[1]:.3f})  {txt}")
