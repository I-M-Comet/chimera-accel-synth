"""A one-layer KAN for each person's own tilt and translation (docs/accel.md 14.8): fit_shift12.py's own model,
  meas ~ R synth + V sum_k G_k(x_k) + U sum_k D_k(x_k)'',
with each articulator's straight gains G_k (turn, 2 per sensor) and D_k (site movement, 3) replaced by splines
of its value (spline_basis.py, 7 knots: ns5). Fitted as fit_shift12.py fits its own tables: the tilt on the
0.3-2 Hz band, then the shift on 0.3-20 Hz with the tilt held, each ridge chosen by leaving one of the person's
sessions 1-5 out; scored on sessions 6 (new words) and 7 (the words of 1-5 again) as R^2 against the measured
energy in three bands. The linear model is the subset of the straight columns, so the four mixes (tilt straight
or curved x shift straight or curved) come from one set of sums. A null (another word's articulators, stretched
to the trial's speech window) is fitted and scored the same way.
Also each mix fitted jointly (tilt and shift together on 0.3-20 Hz, one ridge scaled to each block, as
fit_shift12.py's own_joint): the curved tilt's fast terms are then held by the band they spoil.

The curves are taken of the raw articulators and then smoothed as synth-batch smooths the paths (12 Hz in synth
time: 12 / stretch here), the synthesis's order (sensors.ts poses each frame, then the paths are smoothed); the
straight columns are the same either way.

The first run caches each trial's model readings (gravity-aligned) to <CACHE>/model_readings.npz.
-> <CACHE>/fit_shift_spline.csv, fit_shift_spline_coef.npz (each fit's coefficients and the basis), and from the
joint fit with the tilt curved and the shift straight, the tables the synthesis reads (regenerate, never edit):
  <results>/gyrofit/articCurve_<person>.json  that person's curved tilt (degrees) and the shift fitted with it (mm per
                                             unit articulator from NEUTRAL): synth-batch.ts --curve-table
  accel/src/articCurvePeople.generated.json  the five together, and values to check sensors.ts's curves against
    python fit_shift_spline.py"""
import os
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from paths import RESULTS, CACHE, SYNTHS, TRIALS, FRAC  # noqa: E402  (puts accel/tools on the path)
import compare as C  # noqa: E402
import spline_basis as SB  # noqa: E402

FS = 111.0
SMOOTH = 12.0
CAND = ["jaw", "lipAp", "lipProt", "lipWidth", "labiodental", "tbX", "tbY", "ttX", "ttY", "ttCurl", "root", "larynx"]
SENS = ["S1", "S2", "S3", "S4", "S5"]
K = len(CAND)
BANDS = [(0.3, 2.0), (2.0, 20.0), (0.3, 20.0)]
TILT_BAND, SHIFT_BAND = 0, 2
QS = np.linspace(0.05, 0.95, 7)
RHOS = [0.0, 1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0]

z = np.load(os.path.join(CACHE, "prep_artic.npz"), allow_pickle=True)
acc, reg, trial, subj, sess, content, lens = (z[k] for k in ("acc", "reg", "trial", "subj", "sess", "content", "lens"))
keys = list(z["keys"])
ix = [keys.index(k) for k in CAND]
N = len(lens)
offs = np.r_[0, np.cumsum(lens)]
people = sorted(set(subj))

MR = os.path.join(CACHE, "model_readings.npz")
if not os.path.exists(MR):
    tri = pd.read_csv(TRIALS)
    tri = tri[tri.kind == "word"].drop_duplicates(["subject", "session", "number"]).set_index(["subject", "session", "number"])
    meta = np.load(os.path.join(CACHE, "meas.npz"), allow_pickle=True)["meta"]
    syn = C.Rates([f"{RESULTS}/synth/{s}" for s in SYNTHS], FS, (0.3, 20.0), FRAC, 0.3)
    ys, Rs, ks = [], [], []
    for i in range(N):
        s_, se, num, cont = meta[i][0], int(meta[i][1]), int(meta[i][2]), meta[i][3]
        assert (s_, se, cont) == (subj[i], sess[i], content[i])
        a_raw = acc[offs[i]:offs[i + 1]].astype(float)
        t = np.arange(len(a_raw)) / FS
        gm = C.gravity_dirs(a_raw)
        tr = tri.loc[(s_, se, num)]
        m0, m1 = int(round(tr.meas_start_s * FS)), int(round(tr.meas_end_s * FS))
        one, nat, s0, s1 = syn.pick(cont, m1 - m0)
        assert one.rate == tr.synth_rate
        R = np.array([C.rot_between(g, h) for g, h in zip(C.gravity_dirs(nat), gm)])
        k = (m1 - m0) / max(1, s1 - s0) * tr.fit_scale
        cs, cb = (s0 + s1) / 2 / FS, (m0 + m1) / 2 / FS
        ys.append(np.einsum("tsc,sdc->tsd", one.readings(cont, cs + (t - cb - tr.fit_shift_s) / k, k), R).astype(np.float32))
        Rs.append(R)
        ks.append(k)
        if i % 700 == 0:
            print("model readings", i, "of", N, flush=True)
    np.savez_compressed(MR, y=np.concatenate(ys), R=np.array(Rs), k=np.array(ks), axes0=syn.syns[0].axes0)
zm = np.load(MR)
Y_cat, Rall, kall, axes0 = zm["y"], zm["R"], zm["k"], zm["axes0"]
assert len(Y_cat) == offs[-1]
UP = np.array([0.0, 1.0, 0.0])
Msens = np.stack([np.cross(axes0[:, c], UP) for c in range(3)], 1)[:, :, [0, 2]]
V = np.einsum("isdc,scj->isdj", Rall, Msens) * 1000.0                  # [N, 5, 3, 2] mg per rad
U = np.einsum("isdj,sjc->isdc", Rall, axes0) * 1000.0 / C.G             # [N, 5, 3, 3] mg per m/s^2
PVV, PVU, PUU = (np.einsum("isdj,isdm->isjm", V, V), np.einsum("isdj,isdc->isjc", V, U), np.einsum("isdc,isde->isce", U, U))

train = sess <= 5
win = np.concatenate([np.arange(trial[i, 0], trial[i, 1]) + offs[i] for i in np.flatnonzero(train)])
spec = SB.make_basis(reg[win][:, ix].astype(float), QS)
F = SB.features(np.zeros((1, K)), spec).shape[1]
STRAIGHT = SB.straight_columns(spec)
COLS = {"linear": STRAIGHT, "spline": np.arange(F)}
print(f"{F} features; knots per articulator:", {CAND[c]: len(xi) for c, (xi, _) in enumerate(spec)}, flush=True)

rng = np.random.default_rng(7)
partner = np.empty(N, int)
for i in range(N):
    while True:
        j = int(rng.integers(N))
        if content[j] != content[i]:
            break
    partner[i] = j


def lowpass(x, hi):
    if hi >= 0.45 * FS:
        return x
    sos = butter(2, hi, btype="low", fs=FS, output="sos")
    n = int(2 * FS)
    flat = x.reshape(len(x), -1)
    padded = np.concatenate([np.repeat(flat[:1], n, 0), flat, np.repeat(flat[-1:], n, 0)])
    return sosfiltfilt(sos, padded, axis=0)[n:-n].reshape(x.shape)


def d2(x):
    return np.gradient(np.gradient(x, 1 / FS, axis=0), 1 / FS, axis=0)


def artics(i, null):
    """trial i's articulators on its clock; null: another word's speech window stretched onto this one's"""
    A = reg[offs[i]:offs[i + 1]][:, ix].astype(float)
    if not null:
        return A
    j = partner[i]
    l0, l1 = trial[i]
    Aj = reg[offs[j]:offs[j + 1]][:, ix][trial[j, 0]:trial[j, 1]].astype(float)
    w = np.stack([np.interp(np.linspace(0, 1, l1 - l0), np.linspace(0, 1, len(Aj)), Aj[:, c]) for c in range(K)], 1)
    return np.concatenate([np.repeat(w[:1], l0, 0), w, np.repeat(w[-1:], len(A) - l1, 0)])


# per (null?, band, sensor, person, session): the normal equations over the tilt (F x 2) and shift (F x 3) terms
S = {}
for p in people:
    for se in range(1, 8):
        idx = np.flatnonzero((subj == p) & (sess == se))
        acc_b = {}
        for null in (False, True):
            Gff, Gfa, Gaa = (np.zeros((len(BANDS), len(idx), F, F)) for _ in range(3))
            bG, bD = np.zeros((len(BANDS), len(idx), 5, F, 2)), np.zeros((len(BANDS), len(idx), 5, F, 3))
            rr, yy = np.zeros((len(BANDS), len(idx), 5)), np.zeros((len(BANDS), len(idx), 5))
            for n_, i in enumerate(idx):
                l0, l1 = trial[i]
                Fs = lowpass(SB.features(artics(i, null), spec), SMOOTH / kall[i])
                a_raw = acc[offs[i]:offs[i + 1]].astype(float)
                y = Y_cat[offs[i]:offs[i + 1]].astype(float)
                for b, (lo, hi) in enumerate(BANDS):
                    fb = C.bandpass(Fs, FS, lo, hi)
                    fa, f = d2(fb)[l0:l1], fb[l0:l1]
                    mb = C.bandpass(a_raw, FS, lo, hi)[l0:l1] * 1000.0
                    r = mb - C.bandpass(y, FS, lo, hi)[l0:l1] * 1000.0
                    Gff[b, n_], Gfa[b, n_], Gaa[b, n_] = f.T @ f, f.T @ fa, fa.T @ fa
                    bG[b, n_] = np.einsum("tk,tsd,sdj->skj", f, r, V[i])
                    bD[b, n_] = np.einsum("tk,tsd,sdc->skc", fa, r, U[i])
                    rr[b, n_], yy[b, n_] = (r ** 2).sum((0, 2)), (mb ** 2).sum((0, 2))
            for b in range(len(BANDS)):
                for s in range(5):
                    S[null, b, s, p, se] = dict(
                        GG=np.einsum("ikl,ijm->kjlm", Gff[b], PVV[idx, s]).reshape(2 * F, 2 * F),
                        GD=np.einsum("ikl,ijc->kjlc", Gfa[b], PVU[idx, s]).reshape(2 * F, 3 * F),
                        DD=np.einsum("ikl,ice->kcle", Gaa[b], PUU[idx, s]).reshape(3 * F, 3 * F),
                        bG=bG[b, :, s].sum(0).reshape(-1), bD=bD[b, :, s].sum(0).reshape(-1),
                        rr=rr[b, :, s].sum(), yy=yy[b, :, s].sum())
    print("sums", p, flush=True)


def total(null, b, s, p, ses):
    out = None
    for se in ses:
        e = S[null, b, s, p, se]
        out = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in e.items()} if out is None else \
            {k: out[k] + e[k] for k in out}
    return out


def tix(cols):
    return (cols[:, None] * 2 + np.arange(2)).ravel()


def dix(cols):
    return (cols[:, None] * 3 + np.arange(3)).ravel()


def solve(A, b, rho):
    return np.linalg.lstsq(A + rho * np.trace(A) / len(b) * np.eye(len(b)), b, rcond=None)[0] if rho == 0 else \
        np.linalg.solve(A + rho * np.trace(A) / len(b) * np.eye(len(b)), b)


def fit_tilt(T, it, rho):
    return solve(T["GG"][np.ix_(it, it)], T["bG"][it], rho)


def fit_shift(T, it, g, id_, rho):
    return solve(T["DD"][np.ix_(id_, id_)], T["bD"][id_] - T["GD"][np.ix_(it, id_)].T @ g, rho)


def fit_joint(T, it, id_, rho):
    Att, Atd, Add = T["GG"][np.ix_(it, it)], T["GD"][np.ix_(it, id_)], T["DD"][np.ix_(id_, id_)]
    A = np.block([[Att + rho * np.trace(Att) / len(it) * np.eye(len(it)), Atd],
                  [Atd.T, Add + rho * np.trace(Add) / len(id_) * np.eye(len(id_))]])
    b = np.r_[T["bG"][it], T["bD"][id_]]
    th = np.linalg.lstsq(A, b, rcond=None)[0] if rho == 0 else np.linalg.solve(A, b)
    return th[:len(it)], th[len(it):]


def sse(T, it, g, id_, d):
    e = T["rr"] - 2 * g @ T["bG"][it] + g @ T["GG"][np.ix_(it, it)] @ g
    if d is not None:
        e += -2 * d @ T["bD"][id_] + 2 * g @ T["GD"][np.ix_(it, id_)] @ d + d @ T["DD"][np.ix_(id_, id_)] @ d
    return e


def choose(null, b, s, p, fitter, scorer):
    err = []
    for rho in RHOS:
        e = 0.0
        for k in range(1, 6):
            c = fitter(total(null, b, s, p, [j for j in range(1, 6) if j != k]), rho)
            e += scorer(total(null, b, s, p, [k]), c)
        err.append(e)
    return RHOS[int(np.argmin(err))]


rows, coefs = [], {}


def score(null, s, p, it, g, id_, d, **tags):
    for ts in (6, 7):
        for b, band in enumerate(BANDS):
            T = total(null, b, s, p, [ts])
            rows.append(dict(sensor=SENS[s], subject=p, session=ts, band="%g-%g" % band, null=null, **tags,
                             model=1 - T["rr"] / T["yy"], r2=1 - sse(T, it, g, id_, d) / T["yy"]))


for s, sn in enumerate(SENS):
    for p in people:
        for tb in ("linear", "spline"):
            it = tix(COLS[tb])
            rho_t = choose(False, TILT_BAND, s, p, lambda T, r: fit_tilt(T, it, r), lambda T, g: sse(T, it, g, None, None))
            g, gn = (fit_tilt(total(nu, TILT_BAND, s, p, range(1, 6)), it, rho_t) for nu in (False, True))
            coefs[f"{p}|{sn}|tilt_{tb}"] = g
            score(False, s, p, it, g, None, None, fit="sequential", tilt=tb, shift="none", rho_tilt=rho_t)
            score(True, s, p, it, gn, None, None, fit="sequential", tilt=tb, shift="none", rho_tilt=rho_t)
            for sb in ("linear", "spline"):
                id_ = dix(COLS[sb])
                rho_d = choose(False, SHIFT_BAND, s, p, lambda T, r: fit_shift(T, it, g, id_, r),
                               lambda T, d_: sse(T, it, g, id_, d_))
                d = fit_shift(total(False, SHIFT_BAND, s, p, range(1, 6)), it, g, id_, rho_d)
                dn = fit_shift(total(True, SHIFT_BAND, s, p, range(1, 6)), it, gn, id_, rho_d)
                coefs[f"{p}|{sn}|tilt_{tb}|shift_{sb}"] = d
                score(False, s, p, it, g, id_, d, fit="sequential", tilt=tb, shift=sb, rho_tilt=rho_t, rho_shift=rho_d)
                score(True, s, p, it, gn, id_, dn, fit="sequential", tilt=tb, shift=sb, rho_tilt=rho_t, rho_shift=rho_d)
                rho_j = choose(False, SHIFT_BAND, s, p, lambda T, r: fit_joint(T, it, id_, r),
                               lambda T, gd: sse(T, it, gd[0], id_, gd[1]))
                gj, dj = fit_joint(total(False, SHIFT_BAND, s, p, range(1, 6)), it, id_, rho_j)
                gjn, djn = fit_joint(total(True, SHIFT_BAND, s, p, range(1, 6)), it, id_, rho_j)
                coefs[f"{p}|{sn}|joint|tilt_{tb}|shift_{sb}|tilt"] = gj
                coefs[f"{p}|{sn}|joint|tilt_{tb}|shift_{sb}|shift"] = dj
                score(False, s, p, it, gj, id_, dj, fit="joint", tilt=tb, shift=sb, rho_joint=rho_j)
                score(True, s, p, it, gjn, id_, djn, fit="joint", tilt=tb, shift=sb, rho_joint=rho_j)
    print("fitted", sn, flush=True)

D = pd.DataFrame(rows)
D.to_csv(os.path.join(CACHE, "fit_shift_spline.csv"), index=False)
np.savez(os.path.join(CACHE, "fit_shift_spline_coef.npz"), **coefs,
         **{f"knots|{CAND[c]}": xi for c, (xi, _) in enumerate(spec)},
         **{f"scale|{CAND[c]}": sc for c, (_, sc) in enumerate(spec)})
pd.set_option("display.width", 220)
for ts, nm in ((6, "session 6: new words"), (7, "session 7: the words of 1-5 again")):
    d = D[D.session == ts]
    tab = d.pivot_table(index=["fit", "tilt", "shift"], columns=["band", "null"], values="r2", sort=False) * 100
    print(f"\nR^2 (%), {nm}, mean of 25 person x sensor cells (null = another word's articulators)")
    print(tab.round(2).to_string())
    m = d[(d.tilt == "linear") & (d["shift"] == "none") & ~d.null].groupby("band").model.mean() * 100
    print("model alone:", m.round(2).to_dict())
    pick = lambda f, tb, sb: d[(d.fit == f) & (d.tilt == tb) & (d["shift"] == sb) & ~d.null & (d.band == "0.3-20")] \
        .set_index(["sensor", "subject"]).r2
    base = pick("sequential", "linear", "linear")
    for f, tb, sb in (("sequential", "spline", "linear"), ("sequential", "linear", "spline"), ("sequential", "spline", "spline"),
                      ("joint", "linear", "linear"), ("joint", "spline", "linear"), ("joint", "spline", "spline")):
        print(f"  0.3-20 Hz: {f} tilt {tb} + shift {sb} above sequential straight both (the tables) in "
              f"{(pick(f, tb, sb) > base).sum()} of 25 cells")
    print(f"  0.3-20 Hz: joint curved both above joint straight both in "
          f"{(pick('joint', 'spline', 'spline') > pick('joint', 'linear', 'linear')).sum()} of 25 cells")

# ---------------------------------------------------------------- the tables: the joint fit, tilt curved, shift straight
import json  # noqa: E402

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
nterm = [max(0, len(xi) - 2) for xi, _ in spec]
KNOTS = {CAND[c]: [float(v) for v in xi] if nterm[c] else [] for c, (xi, _) in enumerate(spec)}
SCALES = {CAND[c]: [float(v) for v in sc] if nterm[c] else [] for c, (_, sc) in enumerate(spec)}
J = D[(D.fit == "joint") & (D.tilt == "spline") & (D["shift"] == "linear") & ~D.null]
ridge = J.groupby(["subject", "sensor"]).rho_joint.first()
tilt_tab, shift_tab = {}, {}
for p in people:
    tilt_tab[p], shift_tab[p] = {}, {}
    for sn in SENS:
        g = coefs[f"{p}|{sn}|joint|tilt_spline|shift_linear|tilt"].reshape(F, 2)
        d = coefs[f"{p}|{sn}|joint|tilt_spline|shift_linear|shift"].reshape(K, 3)
        tilt_tab[p][sn] = {ax: {CAND[c]: [float(np.degrees(v)) for v in g[STRAIGHT[c]:STRAIGHT[c] + 1 + nterm[c], j]]
                                for c in range(K)} for j, ax in enumerate("xz")}
        shift_tab[p][sn] = {ax: {CAND[c]: float(1000 * d[c, j]) for c in range(K)} for j, ax in enumerate("xyz")}


def curve_deg(coef_ax, A):
    """the tilt (degrees) about one axis at articulations A [n, 12], as sensors.ts curveTilt computes it"""
    v = np.zeros(len(A))
    for c, a in enumerate(CAND):
        co = np.array(coef_ax[a])
        v += co[0] * A[:, c]
        if nterm[c]:
            v += SB.ns_terms(A[:, c], np.array(KNOTS[a])) @ (co[1:] * np.array(SCALES[a]))
    return v


pts = reg[win][:, ix].astype(float)[[0, 9000, 33000, 77000, 150000]]
check = {"subject": people[0], "articulations": [{a: float(v) for a, v in zip(CAND, r)} for r in pts[1:]],
         "reference": {a: float(v) for a, v in zip(CAND, pts[0])},
         "sensors": {sn: {ax: [float(v) for v in curve_deg(tilt_tab[people[0]][sn][ax], pts[1:]) - curve_deg(tilt_tab[people[0]][sn][ax], pts[:1])]
                          for ax in "xz"} for sn in ("S1", "S4")}}
for p in people:
    out_p = os.path.join(CACHE, f"articCurve_{p}.json")
    json.dump({
        "note": f"accel/tools/gyrofit/fit_shift_spline.py: {p}'s own board tilt as a curve of each articulator (a one-layer "
                f"KAN) and the extra movement of the sites fitted with it, jointly on {p}'s word trials of sessions 1-5 at "
                f"0.3-20 Hz (ridge per sensor in ridge). tilt: per sensor, about the head's forward axis x and lateral axis z, "
                f"per articulator [degrees per unit, then degrees per scaled curved term]: phi(a) = c0 a + sum_m c_m scale_m "
                f"N_m(a), N_m the natural cubic spline's curved terms on knots (none: straight), taken from NEUTRAL. shift: mm "
                f"per unit articulator from NEUTRAL along the head's x, y, z. For synth-batch.ts --curve-table. docs/accel.md 14.8.",
        "subject": p,
        "ridge": {sn: float(ridge[(p, sn)]) for sn in SENS},
        "articulators": CAND,
        "knots": KNOTS,
        "scales": SCALES,
        "tilt": tilt_tab[p],
        "shift": shift_tab[p],
    }, open(out_p, "w", encoding="utf-8"), indent=1)
    print("wrote", out_p)
out = os.path.join(SRC, "articCurvePeople.generated.json")
json.dump({
    "note": "accel/tools/gyrofit/fit_shift_spline.py: each participant's curved board tilt and the movement of the sites fitted "
            "with it (results/gyrofit/articCurve_<person>.json's tilt and shift; the knots and scales are everyone's), and "
            "check: one person's tilt (degrees) at a few articulations from a reference, as fitted, for accel.test.ts. "
            "docs/accel.md 14.8. Regenerate, never edit.",
    "articulators": CAND,
    "knots": KNOTS,
    "scales": SCALES,
    "people": {p: {"tilt": tilt_tab[p], "shift": shift_tab[p]} for p in people},
    "check": check,
}, open(out, "w", encoding="utf-8"), indent=1)
print("wrote", out)
