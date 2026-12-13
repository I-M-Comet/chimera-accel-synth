"""Lip gains (LIP_TILT's terms) per person x sensor against shared ones, S1-S3, from the gyro
(integrated angle, 0.3-2 Hz, span +- 0.4 s; as fit_lip_tilt.py), with each board's alpha (orient_joint.csv,
joint) turning the projections. Fitted on sessions 1-5, R2 on 6-7:
  model   the current LIP_TILT, alpha 0
  shared  one set for everyone (all five people's sessions 1-5)
  person  each person's own sessions 1-5
  shrunk  person, pulled towards shared (ridge; weight by leave-one-session-out within 1-5)
each with alpha 0 and with the person's alpha. Gains with 95% bootstrap CIs (trials), all sessions;
the sessions 1-5 gains (alpha on) to gains_train.json, in the regression's units (MODEL's)."""
import json
import os
import numpy as np
from paths import DATA, RESULTS, CACHE, ARTIC  # noqa: F401
import pandas as pd

os.environ["LO"], os.environ["HI"] = "0.3", "2.0"
from windows import *  # noqa: E402,F401,F403
p2 = np.load(os.path.join(CACHE, "prep_orient.npz"), allow_pickle=True)
sess = np.array([int(k[1]) for k in p2["key"]])
nv, P3, X3 = p2["n"], p2["proj3"], p2["projx3"]
ALPHA = pd.read_csv(os.path.join(CACHE, "orient_joint.csv")).set_index(["subject", "sensor"]).alpha_joint
JAW_DEG = -6.38
KEEP = {0: (["jaw", "lipProt"], ["jaw", "lipAp", "lipWidth"]),
        1: ([], ["jaw", "lipProt", "lipWidth"]),
        2: (["jaw", "lipAp", "lipWidth"], ["lipAp", "lipProt", "lipWidth"])}
# LIP_TILT now, in the regression's units (deg per unit; jaw: multiples of phi times -6.38; S3's turn
# carries phi itself as well; S2's jaw turn is not in its regression, as in fit_lip_tilt.py)
MODEL = {0: [-0.7 * JAW_DEG, 12.7, 0.48 * JAW_DEG, 0.48, 3.4],
         1: [0.45 * JAW_DEG, 2.0, 14.6],
         2: [1.37 * JAW_DEG, 2.8, 3.8, 1.4, 5.7, 6.0]}


def rot(nvec, a):
    k = nvec / np.linalg.norm(nvec)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def blocks(s, use_alpha):
    """per trial: X^T X, X^T Y, Y^T Y (None where the gyro saturated)"""
    T, Pn = KEEP[s]
    out = []
    for i in range(len(lens)):
        if not ok[i, s]:
            out.append(None); continue
        a = np.radians(ALPHA[(subj[i], f"S{s + 1}")]) if use_alpha else 0.0
        Rn = rot(nv[i, s], a)
        p, q = (Rn @ P3[i, s])[:2], (Rn @ X3[i, s])[:2]
        m, r = W[i]
        F = [r[:, cols.index(c)] for c in T]; G = [r[:, cols.index(c)] for c in Pn]
        X = np.vstack([np.stack([f * p[d] for f in F] + [g * q[d] for g in G], 1) for d in range(2)])
        Y = np.concatenate([m[:, s, d] for d in range(2)])
        out.append((X.T @ X, X.T @ Y, Y @ Y))
    return out


def tot(B, idx):
    xs = [B[i] for i in idx if B[i] is not None]
    return sum(b[0] for b in xs), sum(b[1] for b in xs), sum(b[2] for b in xs)


def r2(B, idx, g):
    XX, XY, YY = tot(B, idx)
    return 1 - (YY - 2 * g @ XY + g @ XX @ g) / YY


def solve(B, idx, prior=None, lam=0.0):
    XX, XY, _ = tot(B, idx)
    if prior is None or lam == 0:
        return np.linalg.solve(XX, XY)
    D = lam * np.diag(np.diag(XX))
    return np.linalg.solve(XX + D, XY + D @ prior)


rng = np.random.default_rng(5)
LAMS = [0.01, 0.03, 0.1, 0.3, 1, 3, 10]
rows, gains = [], []
train = {}  # alpha on, sessions 1-5: the gains prep_person.py uses
people = np.unique(subj)
for s in range(3):
    labels = [f"turn.{c}" for c in KEEP[s][0]] + [f"twist.{c}" for c in KEEP[s][1]]
    for use_alpha in (False, True):
        B = blocks(s, use_alpha)
        train_all = np.flatnonzero(sess <= 5)
        g_sh = solve(B, train_all)
        for sj in people:
            tr = np.flatnonzero((subj == sj) & (sess <= 5)); te = np.flatnonzero((subj == sj) & (sess >= 6))
            g_pp = solve(B, tr)
            # ridge weight by leave-one-session-out within 1-5
            cv = []
            for lam in LAMS:
                e = 0.0
                for so in range(1, 6):
                    a_ = np.flatnonzero((subj == sj) & (sess <= 5) & (sess != so)); b_ = np.flatnonzero((subj == sj) & (sess == so))
                    e += r2(B, b_, solve(B, a_, g_sh, lam))
                cv.append(e)
            lam = LAMS[int(np.argmax(cv))]
            g_sk = solve(B, tr, g_sh, lam)
            row = dict(sensor=f"S{s + 1}", subject=sj, alpha=use_alpha, lam=lam,
                       shared=r2(B, te, g_sh), person=r2(B, te, g_pp), shrunk=r2(B, te, g_sk))
            if not use_alpha:
                row["model"] = r2(B, te, np.array(MODEL[s]))
            rows.append(row)
            if use_alpha:
                train.setdefault(f"S{s + 1}", dict(labels=labels, model=MODEL[s], shared=g_sh.tolist(), person={}, shrunk={}))
                train[f"S{s + 1}"]["person"][sj] = g_pp.tolist()
                train[f"S{s + 1}"]["shrunk"][sj] = g_sk.tolist()
                # gains on all sessions with a bootstrap CI over trials
                al = np.flatnonzero((subj == sj)); al = al[[B[i] is not None for i in al]]
                g_all = solve(B, al)
                bs = np.array([solve(B, al[rng.integers(0, len(al), len(al))]) for _ in range(200)])
                for k, lab in enumerate(labels):
                    gains.append(dict(sensor=f"S{s + 1}", term=lab, subject=sj, gain=g_all[k], lo=np.percentile(bs[:, k], 2.5), hi=np.percentile(bs[:, k], 97.5)))
        if use_alpha:
            al = np.flatnonzero([b is not None for b in B])
            g_all = solve(B, al)
            bs = np.array([solve(B, al[rng.integers(0, len(al), len(al))]) for _ in range(200)])
            for k, lab in enumerate(labels):
                gains.append(dict(sensor=f"S{s + 1}", term=lab, subject="all", gain=g_all[k], lo=np.percentile(bs[:, k], 2.5), hi=np.percentile(bs[:, k], 97.5)))

R = pd.DataFrame(rows); G = pd.DataFrame(gains)
json.dump(train, open(os.path.join(CACHE, "gains_train.json"), "w"), indent=1)
R.to_csv(os.path.join(CACHE, "gains_r2.csv"), index=False); G.to_csv(os.path.join(CACHE, "gains.csv"), index=False)
pd.set_option("display.width", 250)
print("held-out R2 (sessions 6-7), gyro angle 0.3-2 Hz\n")
print(R.round(3).to_string(index=False))
print("\nmean over people:")
print(R.groupby(["sensor", "alpha"])[["model", "shared", "person", "shrunk"]].mean().round(3).to_string())


def fmt(r):
    v, lo, hi = r.gain, r.lo, r.hi
    if r.term.endswith("jaw"):
        v, lo, hi = v / JAW_DEG, hi / JAW_DEG, lo / JAW_DEG
    return f"{v:6.2f} [{lo:6.2f},{hi:6.2f}]"


G["txt"] = G.apply(fmt, axis=1)
print("\ngains with alpha, all sessions (jaw terms as multiples of phi; others deg per unit), 95% CI:")
print(G.pivot_table(index=["sensor", "term"], columns="subject", values="txt", aggfunc="first").to_string())
