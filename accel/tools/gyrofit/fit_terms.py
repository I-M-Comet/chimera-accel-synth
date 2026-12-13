"""Joint fit per sensor: turn about the head's lateral axis (theta) and twist about the board's own X
(psi), each linear in jaw, lipAp, lipProt, lipWidth (deg per unit), on both gyro axes."""
import os, sys
import numpy as np
from paths import DATA, RESULTS, CACHE, ARTIC  # noqa: F401
from windows import *  # noqa: F401,F403
projx = z["projx"]
NM = ["jaw", "lipAp", "lipProt", "lipWidth"]
def des(s, idx, null=False, which=("t", "p")):
    X, Y = [], []
    for i in idx:
        if not ok[i, s]: continue
        m, r = W[i]
        if null:
            r2 = W[partner[i]][1]; u = np.linspace(0, len(r2) - 1, len(m))
            r = np.stack([np.interp(u, np.arange(len(r2)), r2[:, c]) for c in range(r2.shape[1])], 1)
        F = np.stack([r[:, cols.index(n)] for n in NM], 1)
        for d in range(2):
            blocks = ([F * proj[i, s, d]] if "t" in which else []) + ([F * projx[i, s, d]] if "p" in which else [])
            X.append(np.hstack(blocks)); Y.append(m[:, s, d])
    return np.vstack(X), np.concatenate(Y)
def run(s, null=False, which=("t", "p")):
    idx = np.arange(len(lens)); Xa, Ya = des(s, idx, null, which); g, *_ = np.linalg.lstsq(Xa, Ya, rcond=None)
    num = den = 0.0; per = []
    for sj in np.unique(subj):
        Xt, Yt = des(s, idx[subj != sj], null, which); gt, *_ = np.linalg.lstsq(Xt, Yt, rcond=None)
        Xe, Ye = des(s, idx[subj == sj], null, which); num += ((Ye - Xe @ gt) ** 2).sum(); den += (Ye ** 2).sum(); per.append(gt)
    return g, 1 - num / den, np.array(per)
print("band", BAND, "| gains deg per unit [jaw, lipAp, lipProt, lipWidth]")
for s in range(3):
    g, cv, per = run(s); _, cvn, _ = run(s, True)
    _, cvt, _ = run(s, which=("t",)); _, cvp, _ = run(s, which=("p",))
    print(f"S{s+1}: LOSO R2 {cv:.3f} (turn only {cvt:.3f}, twist only {cvp:.3f}; null {cvn:.3f})")
    print(f"   turn  {np.round(g[:4], 2)}   per-subject range {np.round(per[:, :4].min(0), 1)} .. {np.round(per[:, :4].max(0), 1)}")
    print(f"   twist {np.round(g[4:], 2)}   per-subject range {np.round(per[:, 4:].min(0), 1)} .. {np.round(per[:, 4:].max(0), 1)}")
