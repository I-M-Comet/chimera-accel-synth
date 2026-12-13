"""Per gyro axis, no projection: measured angle on axis d of sensor s ~ articulators (deg per unit)."""
import os, sys
import numpy as np
from paths import DATA, RESULTS, CACHE, ARTIC  # noqa: F401
from windows import *  # noqa: F401,F403
NM = ["jaw", "lipAp", "lipProt", "lipWidth"]
def des(s, d, idx, null=False):
    X, Y = [], []
    for i in idx:
        if not ok[i, s]: continue
        m, r = W[i]
        if null:
            r2 = W[partner[i]][1]; u = np.linspace(0, len(r2) - 1, len(m))
            r = np.stack([np.interp(u, np.arange(len(r2)), r2[:, c]) for c in range(r2.shape[1])], 1)
        X.append(np.stack([r[:, cols.index(n)] for n in NM], 1)); Y.append(m[:, s, d])
    return np.vstack(X), np.concatenate(Y)
for s in range(3):
    for d, an in enumerate("XY"):
        out = []
        for null in (False, True):
            idx = np.arange(len(lens)); Xa, Ya = des(s, d, idx, null); g, *_ = np.linalg.lstsq(Xa, Ya, rcond=None)
            num = den = 0.0
            for sj in np.unique(subj):
                Xt, Yt = des(s, d, idx[subj != sj], null); gt, *_ = np.linalg.lstsq(Xt, Yt, rcond=None)
                Xe, Ye = des(s, d, idx[subj == sj], null); num += ((Ye - Xe @ gt) ** 2).sum(); den += (Ye ** 2).sum()
            out.append((g, 1 - num / den))
        print(f"S{s+1} {an}: gains {np.round(out[0][0], 2)} (deg per unit jaw, lipAp, lipProt, lipWidth)  LOSO R2 {out[0][1]:.3f}  null {out[1][1]:.3f}")
