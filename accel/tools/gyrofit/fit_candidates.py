"""Fit each board's turn about the head's lateral axis to lip/jaw regressors, against the measured
gyro angle (X, Y; band-passed). Leave-one-subject-out R2, per-trial r against a null."""
import numpy as np
from windows import *  # noqa: F401,F403


def feats(name, r):
    if name == "tan3-phi":
        return r[:, cols.index("tan3")] - r[:, cols.index("phi")]
    if name == "chord3-phi":
        return r[:, cols.index("chord3")] - r[:, cols.index("phi")]
    return r[:, cols.index(name)]


def design(s, names, idx, null=False):
    X, Y = [], []
    for i in idx:
        if not ok[i, s]:
            continue
        m, r = W[i]
        if null:
            r2 = W[partner[i]][1]
            u = np.linspace(0, len(r2) - 1, len(m))
            r = np.stack([np.interp(u, np.arange(len(r2)), r2[:, c]) for c in range(r2.shape[1])], 1)
        F = np.stack([feats(nm, r) for nm in names], 1)        # [L, K]
        for d in range(2):
            X.append(F * proj[i, s, d])
            Y.append(m[:, s, d])
    return np.vstack(X), np.concatenate(Y)


def fit(s, names, null=False):
    idx = np.arange(len(lens))
    Xa, Ya = design(s, names, idx, null)
    g, *_ = np.linalg.lstsq(Xa, Ya, rcond=None)
    r2_in = 1 - ((Ya - Xa @ g) ** 2).sum() / (Ya ** 2).sum()
    # leave one subject out
    num = den = 0.0
    for sj in np.unique(subj):
        tr, te = idx[subj != sj], idx[subj == sj]
        Xt, Yt = design(s, names, tr, null)
        gt, *_ = np.linalg.lstsq(Xt, Yt, rcond=None)
        Xe, Ye = design(s, names, te, null)
        num += ((Ye - Xe @ gt) ** 2).sum()
        den += (Ye ** 2).sum()
    return g, r2_in, 1 - num / den


SETS = {
    0: [["phi"], ["tan1"], ["phi", "tan1"], ["chord1"], ["jaw", "lipAp", "lipProt", "lipWidth"]],
    1: [["phi"], ["cdx"], ["cdy"], ["phi", "cdx", "cdy", "cdz"], ["jaw", "lipAp", "lipProt", "lipWidth"]],
    2: [["phi"], ["tan3"], ["phi", "tan3-phi"], ["chord3"], ["phi", "chord3-phi"], ["jaw", "lipAp", "lipProt", "lipWidth"]],
    3: [["phi"], ["jaw", "lipAp", "lipProt", "lipWidth"]],
    4: [["phi"], ["jaw", "lipAp", "lipProt", "lipWidth"]],
}
print(f"band {BAND} Hz; gains: angle regressors dimensionless, articulators deg per unit, corner deg per cm")
for s, sets in SETS.items():
    print(f"S{s + 1}  (meas rms X {np.sqrt(np.mean(np.concatenate([W[i][0][:, s, 0] for i in range(len(W)) if ok[i, s]]) ** 2)):.2f} deg, "
          f"Y {np.sqrt(np.mean(np.concatenate([W[i][0][:, s, 1] for i in range(len(W)) if ok[i, s]]) ** 2)):.2f} deg)")
    for names in sets:
        g, r2, cv = fit(s, names)
        gn, r2n, cvn = fit(s, names, null=True)
        print(f"   {'+'.join(names):32s} gain {np.array2string(g, precision=2, suppress_small=True):34s} R2 {r2:6.3f}  LOSO {cv:6.3f}   | null R2 {r2n:6.3f} LOSO {cvn:6.3f}")
