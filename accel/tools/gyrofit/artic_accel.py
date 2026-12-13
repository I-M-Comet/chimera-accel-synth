"""Which of the engine's articulators explain each sensor's measured acceleration (accel only,
docs/accel.md 14.7).

Per person x sensor, the three axes' readings, band-passed (LO-HI Hz, default 0.3-2: the boards'
tilt), are regressed on the articulators band-passed the same way. Each axis has its own
coefficients, so the board's orientation needs no model. Fitted on sessions 1-5 and scored on 6-7 as
R^2 pooled over the three axes (mean over the five people). Null: the same fit with another word's
articulators, stretched to the trial's window. Sets: the proposed inputs per sensor, the current
model's, all 12; and each articulator added to or dropped from the proposal, and dropped from all
12 (what it adds that no other one carries). velum is a control that should add nothing.
Reads prep_artic.npz (prep_artic.py); writes artic_accel_<band>.csv and artic_accel_terms_<band>.csv."""
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from paths import CACHE  # noqa: E402  (puts accel/tools on the path)
import compare as C  # noqa: E402

FS = 111.0
LO, HI = float(os.environ.get("LO", 0.3)), float(os.environ.get("HI", 2.0))
TEST = [int(v) for v in os.environ.get("TEST", "6,7").split(",")]   # session 6: 100 words not in 1-5; 7: words of 1-5 again
TAG = f"{LO:g}-{HI:g}" + ("" if TEST == [6, 7] else "_s" + "".join(map(str, TEST)))
CAND = ["jaw", "lipAp", "lipProt", "lipWidth", "labiodental", "tbX", "tbY", "ttX", "ttY", "ttCurl", "root", "larynx"]
USE = CAND + ["velum"]
SENS = ["S1", "S2", "S3", "S4", "S5"]
PROPOSED = {
    "S1": ["lipAp", "lipProt", "lipWidth"],
    "S2": ["jaw", "lipAp", "lipProt", "lipWidth"],
    "S3": ["jaw", "lipAp", "lipProt", "lipWidth", "labiodental"],
    "S4": ["jaw"],
    "S5": ["tbX", "tbY", "ttX", "ttY", "ttCurl", "root", "larynx"],
}
CHOSEN = {  # docs/accel.md 14.7's choice from the data
    "S1": ["lipAp", "lipProt", "lipWidth"],
    "S2": ["jaw", "lipAp", "lipProt", "lipWidth", "labiodental"],
    "S3": ["jaw", "lipAp", "lipProt", "lipWidth", "labiodental"],
    "S4": ["jaw"],
    "S5": ["jaw", "tbX", "tbY", "root", "larynx"],
}
MODEL = {   # what sensors.ts's pose() reads, through the engine's geometry or LIP_TILT
    "S1": ["jaw", "lipAp", "lipProt", "lipWidth", "labiodental"],
    "S2": ["jaw", "lipAp", "lipProt", "lipWidth", "labiodental"],
    "S3": ["jaw", "lipAp", "lipProt", "lipWidth", "labiodental"],
    "S4": ["jaw"],
    "S5": ["jaw", "tbX", "tbY", "larynx"],
}

z = np.load(os.path.join(CACHE, "prep_artic.npz"), allow_pickle=True)
acc, reg, trial, subj, sess, content, lens = (z[k] for k in ("acc", "reg", "trial", "subj", "sess", "content", "lens"))
keys = list(z["keys"])
ix = [keys.index(k) for k in USE]
K, N = len(USE), len(lens)
offs = np.r_[0, np.cumsum(lens)]

X, Y = [], []
for i in range(N):
    a = C.bandpass(acc[offs[i]:offs[i + 1]].astype(float), FS, LO, HI) * 1000.0   # mg [T, 5, 3]
    r = C.bandpass(reg[offs[i]:offs[i + 1]][:, ix].astype(float), FS, LO, HI)
    l0, l1 = trial[i]
    X.append(r[l0:l1])
    Y.append(a[l0:l1])

rng = np.random.default_rng(7)
partner = np.empty(N, int)
for i in range(N):
    while True:
        j = int(rng.integers(N))
        if content[j] != content[i]:
            break
    partner[i] = j


def stretch(x, n):
    u = np.linspace(0, 1, n)
    v = np.linspace(0, 1, len(x))
    return np.stack([np.interp(u, v, x[:, c]) for c in range(x.shape[1])], 1)


# per-trial sufficient statistics: any subset is then a sub-block
G = np.zeros((N, K, K)); Gn = np.zeros((N, K, K))
Cxy = np.zeros((N, 5, K, 3)); Cn = np.zeros((N, 5, K, 3)); yy = np.zeros((N, 5))
for i in range(N):
    xn = stretch(X[partner[i]], len(X[i]))
    G[i], Gn[i] = X[i].T @ X[i], xn.T @ xn
    Cxy[i] = np.einsum("tk,tsa->ska", X[i], Y[i])
    Cn[i] = np.einsum("tk,tsa->ska", xn, Y[i])
    yy[i] = (Y[i] ** 2).sum(axis=(0, 2))

people = sorted(set(subj))
train = {p: np.flatnonzero((subj == p) & (sess <= 5)) for p in people}
test = {p: np.flatnonzero((subj == p) & np.isin(sess, TEST)) for p in people}


ALL_TRAIN = np.flatnonzero(sess <= 5)


def sse(p, s, names, null=False, shared=False):
    """per test trial of person p: (SSE, SS) of sensor s's three axes for the set `names`, fitted on
    p's sessions 1-5 (shared: everyone's)"""
    te = test[p]
    if not names:
        return yy[te, s], yy[te, s]
    S = [USE.index(n) for n in names]
    Gm, Cm = (Gn, Cn) if null else (G, Cxy)
    tr = ALL_TRAIN if shared else train[p]
    A = Gm[tr].sum(0)[np.ix_(S, S)]
    B = Cm[tr, s].sum(0)[S]
    beta = np.linalg.solve(A + 1e-6 * np.trace(A) / len(S) * np.eye(len(S)), B)   # [|S|, 3]
    Gt = Gm[te][:, S][:, :, S]
    Ct = Cm[te, s][:, S]
    e = yy[te, s] - 2 * np.einsum("tka,ka->t", Ct, beta) + np.einsum("ka,tkl,la->t", beta, Gt, beta)
    return e, yy[te, s]


def r2(p, s, names, null=False, shared=False):
    e, ss = sse(p, s, names, null, shared)
    return 1 - e.sum() / ss.sum()


rows = []
for s, sn in enumerate(SENS):
    sets = {"jaw": ["jaw"], "proposed": PROPOSED[sn], "model": MODEL[sn], "chosen": CHOSEN[sn], "all12": CAND}
    for p in people:
        for name, names in sets.items():
            rows.append(dict(sensor=sn, subject=p, set=name, r2=r2(p, s, names), r2_null=r2(p, s, names, True)))
        for name in ("chosen", "all12"):
            names = sets[name]
            rows.append(dict(sensor=sn, subject=p, set=name + "_shared", r2=r2(p, s, names, shared=True), r2_null=r2(p, s, names, True, True)))
D = pd.DataFrame(rows)
D.to_csv(os.path.join(CACHE, f"artic_accel_{TAG}.csv"), index=False)

pd.set_option("display.width", 220)
print(f"band {LO}-{HI} Hz; {N} word trials; train sessions 1-5, test {TEST} ({sum(len(v) for v in test.values())} trials)")
print("\ntest R^2 (%, pooled over the three axes, mean over people); null in brackets")
tab = D.groupby(["sensor", "set"])[["r2", "r2_null"]].mean().unstack("set") * 100
order = ["jaw", "proposed", "model", "chosen", "all12", "chosen_shared", "all12_shared"]
print(pd.DataFrame({k: [f"{tab[('r2', k)][sn]:.1f} ({tab[('r2_null', k)][sn]:.1f})" for sn in SENS] for k in order}, index=SENS).to_string())
print("\nper person, proposed / all12 (%):")
pp = D.pivot_table(index="sensor", columns=["subject", "set"], values="r2") * 100
print(pd.DataFrame({p: [f"{pp[(p, 'proposed')][sn]:.1f} / {pp[(p, 'all12')][sn]:.1f}" for sn in SENS] for p in people}, index=SENS).to_string())


def delta(s, with_, without, null=False):
    """per person: R^2 gain of `with_` over `without`; per test trial (all people): the gain in that trial's share"""
    g, d = [], []
    for p in people:
        e1, ss = sse(p, s, with_, null)
        e0, _ = sse(p, s, without, null)
        g.append((e0.sum() - e1.sum()) / ss.sum())
        d.append((e0 - e1) / np.maximum(ss, 1e-12))
    return np.array(g), np.concatenate(d)


terms = []
for s, sn in enumerate(SENS):
    prop = PROPOSED[sn]
    for c in USE:
        inside = c in prop
        w, wo = (prop, [x for x in prop if x != c]) if inside else (prop + [c], prop)
        g, d = delta(s, w, wo)
        gn, _ = delta(s, w, wo, null=True)
        if c in CAND:
            ga, _ = delta(s, CAND, [x for x in CAND if x != c])
        else:
            ga, _ = delta(s, CAND + [c], CAND)
        terms.append(dict(sensor=sn, artic=c, proposed=inside, gain=g.mean(), people_up=int((g > 0).sum()),
                          p=wilcoxon(d).pvalue if np.any(d) else 1.0, gain_null=gn.mean(), unique=ga.mean(),
                          unique_people_up=int((ga > 0).sum())))
T = pd.DataFrame(terms)
T.to_csv(os.path.join(CACHE, f"artic_accel_terms_{TAG}.csv"), index=False)
print("\nper articulator: gain = R^2 of the proposal with it minus without it (in the proposal: dropped; not in it: added),")
print("in % points, mean over people; up = people (of 5) it helps; p = Wilcoxon over test trials; null = the same gain")
print("with another word's articulators; unique = all 12 minus all 12 without it (velum: added to all 12)")
for sn in SENS:
    t = T[T.sensor == sn].copy()
    t["in"] = np.where(t.proposed, "*", "")
    for c in ("gain", "gain_null", "unique"):
        t[c] = (t[c] * 100).round(2)
    t["p"] = t.p.map(lambda v: f"{v:.0e}")
    print(f"\n{sn} (* = proposed)")
    print(t[["artic", "in", "gain", "people_up", "p", "gain_null", "unique", "unique_people_up"]].to_string(index=False))
