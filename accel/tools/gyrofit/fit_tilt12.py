"""Each board's tilt from all 12 articulators, shared by everyone, fitted to the accelerometers on
top of the current model (docs/accel.md 14.8). Writes accel/src/articTilt.generated.json.

The model: the board turns by d = sum_k G_k (a_k - neutral_k) about the head's forward axis x
(roll) and lateral axis z (turn), G_k shared by the five people (12 articulators x 2 axes per
sensor). A small turn d moves the still head's reading by M d (rows: board axis x up), and the
synthetic reading reaches the measured board frame by the per-trial gravity alignment R
(compare.py). So the measured reading's tilt band (0.3-2 Hz) is
  meas ~ R synth + R M sum_k G_k x_k(t),
linear in G: fitted by ridge least squares on the residual meas - R synth over sessions 1-5 (the
ridge chosen by leaving one session out), scored on session 6 (100 words not in 1-5) and 7 (the
words of 1-5 again) as R^2 against the measured energy. Rotation about the head's vertical axis
(y) does not move a still board's gravity reading, so it is not fitted.

Compared: the current model alone, + the shared tilt, the shared tilt fitted without the person
scored (a new person), one person's own tilt, a null (another word's articulators), and the same
with each person x sensor's rotation about gravity (alpha, orient.py) after R. Reads
prep_artic.npz (measured acceleration with glitches replaced, articulators re-timed) and the
current synthesis (results/synth/male_lip, paths.TRIALS's timing; SYNTH=<folder under results/synth> to
check another, e.g. male_tilt, made with this fit: then its R^2 is "model" and nothing is written).

Each person's own fit (sessions 1-5 of that person, its ridge chosen by leaving one of their sessions
out) -> <results>/gyrofit/articTilt_<person>.json, in the same form as the shared table:
synth-batch.ts --tilt-table synthesizes with it, tilt_person.py compares the three. The five together
-> accel/src/articTiltPeople.generated.json, the page's choice of whose tilt (sensors.ts ARTIC_TILT_PEOPLE).

RATES=0.8,...: the same fit with the model said at slower engine rates too, each word at the rate nearest its
length (paths.py; prep_artic.py with the same RATES first) -> fit_tilt12_rates.csv; no table is written."""
import json, os
import numpy as np
import pandas as pd

from paths import RESULTS, CACHE, RATES, SYNTHS, TRIALS, TAG, FRAC  # noqa: E402  (puts accel/tools on the path)
import compare as C  # noqa: E402

FS = 111.0
SYNTH = os.environ.get("SYNTH", "male_lip")
LO, HI = 0.3, 2.0
CAND = ["jaw", "lipAp", "lipProt", "lipWidth", "labiodental", "tbX", "tbY", "ttX", "ttY", "ttCurl", "root", "larynx"]
SENS = ["S1", "S2", "S3", "S4", "S5"]
K, J = len(CAND), 2              # articulators, turn axes (head x, head z)
OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src", "articTilt.generated.json"))
OUT_PEOPLE = os.path.join(os.path.dirname(OUT), "articTiltPeople.generated.json")

z = np.load(os.path.join(CACHE, f"prep_artic{TAG}.npz"), allow_pickle=True)
acc, reg, trial, subj, sess, content, lens = (z[k] for k in ("acc", "reg", "trial", "subj", "sess", "content", "lens"))
keys = list(z["keys"])
ix = [keys.index(k) for k in CAND]
N = len(lens)
offs = np.r_[0, np.cumsum(lens)]
tri = pd.read_csv(TRIALS)
tri = tri[tri.kind == "word"].drop_duplicates(["subject", "session", "number"]).set_index(["subject", "session", "number"])
meta = np.load(os.path.join(CACHE, "meas.npz"), allow_pickle=True)["meta"]
assert not (RATES and SYNTH != "male_lip"), "RATES fits male_lip's model at several rates; SYNTH scores another folder"
syn = C.Rates([f"{RESULTS}/synth/{s}" for s in ([SYNTH] if SYNTH != "male_lip" else SYNTHS)], FS, (0.3, 20.0), FRAC, 0.3)
axes0 = syn.syns[0].axes0                                   # [5, 3 axes, 3 head comps]
UP = np.array([0.0, 1.0, 0.0])
# reading change per radian of turn about head x and head z: [5, 3 axes, 2]
Msens = np.stack([np.cross(axes0[:, c], UP) for c in range(3)], 1)[:, :, [0, 2]]
alpha = pd.read_csv(f"{CACHE}/orient.csv").set_index(["subject", "sensor"]).alpha_train


def about(n, a):
    """rotation by a (rad) about the unit vector n, right-handed"""
    Kx = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    return np.eye(3) + np.sin(a) * Kx + (1 - np.cos(a)) * Kx @ Kx


rng = np.random.default_rng(7)
partner = np.empty(N, int)
for i in range(N):
    while True:
        j = int(rng.integers(N))
        if content[j] != content[i]:
            break
    partner[i] = j

X = []
for i in range(N):
    r = C.bandpass(reg[offs[i]:offs[i + 1]][:, ix].astype(float), FS, LO, HI)
    l0, l1 = trial[i]
    X.append(r[l0:l1])

# per trial and sensor, with alpha (a) and without (0): residual stats against the articulators
st = {k: [] for k in ("G", "Gn", "Wa", "W0", "Wna", "Wn0", "rra", "rr0", "yy", "Pa", "P0", "Va", "V0")}
for i in range(N):
    s_, se, num, cont = meta[i][0], int(meta[i][1]), int(meta[i][2]), meta[i][3]
    assert (s_, se, cont) == (subj[i], sess[i], content[i])
    a_raw = acc[offs[i]:offs[i + 1]].astype(float)
    n = len(a_raw)
    t = np.arange(n) / FS
    gm = C.gravity_dirs(a_raw)
    tr = tri.loc[(s_, se, num)]
    m0, m1 = int(round(tr.meas_start_s * FS)), int(round(tr.meas_end_s * FS))
    one, nat, s0, s1 = syn.pick(cont, m1 - m0)
    assert one.rate == tr.synth_rate, (s_, se, num, one.rate, tr.synth_rate)
    R = np.array([C.rot_between(g, h) for g, h in zip(C.gravity_dirs(nat), gm)])
    k = (m1 - m0) / max(1, s1 - s0) * tr.fit_scale
    cs, cb = (s0 + s1) / 2 / FS, (m0 + m1) / 2 / FS
    y = np.einsum("tsc,sdc->tsd", one.readings(cont, cs + (t - cb - tr.fit_shift_s) / k, k), R)
    Ra = np.array([about(gm[s], np.radians(alpha[(s_, SENS[s])])) for s in range(5)])
    ya = np.einsum("tsc,sdc->tsd", y, Ra)
    l0, l1 = trial[i]
    mb = C.bandpass(a_raw, FS, LO, HI)[l0:l1] * 1000.0             # mg
    yb0 = C.bandpass(y, FS, LO, HI)[l0:l1] * 1000.0
    yba = C.bandpass(ya, FS, LO, HI)[l0:l1] * 1000.0
    V0 = np.einsum("sdc,scj->sdj", R, Msens) * 1000.0              # [5, 3, 2] mg per rad
    Va = np.einsum("sde,sej->sdj", Ra, V0)
    x = X[i]
    xn = np.stack([np.interp(np.linspace(0, 1, len(x)), np.linspace(0, 1, len(X[partner[i]])), X[partner[i]][:, c]) for c in range(K)], 1)
    ra, r0 = mb - yba, mb - yb0
    st["G"].append(x.T @ x); st["Gn"].append(xn.T @ xn)
    st["Wa"].append(np.einsum("tk,tsd->skd", x, ra)); st["W0"].append(np.einsum("tk,tsd->skd", x, r0))
    st["Wna"].append(np.einsum("tk,tsd->skd", xn, ra)); st["Wn0"].append(np.einsum("tk,tsd->skd", xn, r0))
    st["rra"].append((ra ** 2).sum((0, 2))); st["rr0"].append((r0 ** 2).sum((0, 2))); st["yy"].append((mb ** 2).sum((0, 2)))
    st["Va"].append(Va); st["V0"].append(V0)
    st["Pa"].append(np.einsum("sdj,sdk->sjk", Va, Va)); st["P0"].append(np.einsum("sdj,sdk->sjk", V0, V0))
    if i % 700 == 0:
        print(i, flush=True)
st = {k: np.array(v) for k, v in st.items()}
people = sorted(set(subj))


def stats(s, use_alpha=True, null=False):
    G = st["Gn"] if null else st["G"]
    W = st[("Wn" if null else "W") + ("a" if use_alpha else "0")][:, s]
    V = (st["Va"] if use_alpha else st["V0"])[:, s]
    P = (st["Pa"] if use_alpha else st["P0"])[:, s]
    rr = (st["rra"] if use_alpha else st["rr0"])[:, s]
    return G, np.einsum("ikd,idj->ikj", W, V), P, rr


def fit(idx, G, B, P, rho):
    A = np.einsum("ikl,ijm->kjlm", G[idx], P[idx]).reshape(K * J, K * J)
    b = B[idx].sum(0).reshape(K * J)
    lam = rho * np.trace(A) / (K * J)
    return np.linalg.solve(A + lam * np.eye(K * J), b).reshape(K, J)


def sse(idx, G, B, P, rr, g):
    return rr[idx] - 2 * np.einsum("kj,ikj->i", g, B[idx]) + np.einsum("kj,ikl,ijm,lm->i", g, G[idx], P[idx], g)


RHOS = [0.0, 1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.3]
tr15 = sess <= 5


def choose_rho(G, B, P, rr, base):
    """leave one of sessions 1-5 out (all people in `base`)"""
    err = []
    for rho in RHOS:
        e = 0.0
        for k in range(1, 6):
            fi, te = np.flatnonzero(base & tr15 & (sess != k)), np.flatnonzero(base & (sess == k))
            e += sse(te, G, B, P, rr, fit(fi, G, B, P, rho)).sum()
        err.append(e)
    return RHOS[int(np.argmin(err))]


rows, gains = [], {}
owns = {p: {} for p in people}
for s, sn in enumerate(SENS):
    S0, Sa, Sn = stats(s, use_alpha=False), stats(s), stats(s, use_alpha=False, null=True)
    rr0, rra = S0[3], Sa[3]
    rho = choose_rho(*S0, tr15)
    g = gains[sn] = fit(np.flatnonzero(tr15), *S0[:3], rho)
    ga = fit(np.flatnonzero(tr15), *Sa[:3], choose_rho(*Sa, tr15))
    gn = fit(np.flatnonzero(tr15), *Sn[:3], rho)
    lopo = {p: fit(np.flatnonzero(tr15 & (subj != p)), *S0[:3], rho) for p in people}
    for p in people:
        rho_p = choose_rho(*S0, subj == p)
        own = owns[p][sn] = fit(np.flatnonzero(tr15 & (subj == p)), *S0[:3], rho_p)
        owns[p][sn + "_rho"] = rho_p
        for ts in (6, 7):
            te = np.flatnonzero((subj == p) & (sess == ts))
            yy = st["yy"][te, s].sum()
            r2 = lambda S, g_: 1 - sse(te, *S, g_).sum() / yy
            rows.append(dict(sensor=sn, subject=p, session=ts, model=1 - rr0[te].sum() / yy, shared=r2(S0, g),
                             new_person=r2(S0, lopo[p]), own=r2(S0, own), null=r2(Sn, gn),
                             model_alpha=1 - rra[te].sum() / yy, shared_alpha=r2(Sa, ga)))
    sp = np.array([lopo[p] for p in people])
    print(f"\n{sn}: ridge {rho}; gains (deg per unit articulator; x = about the head's forward axis, z = lateral) "
          f"and the range over the five leave-one-person-out fits")
    for k, a in enumerate(CAND):
        print(f"  {a:12s} x {np.degrees(g[k, 0]):+7.2f} [{np.degrees(sp[:, k, 0].min()):+7.2f}, {np.degrees(sp[:, k, 0].max()):+7.2f}]"
              f"   z {np.degrees(g[k, 1]):+7.2f} [{np.degrees(sp[:, k, 1].min()):+7.2f}, {np.degrees(sp[:, k, 1].max()):+7.2f}]")

D = pd.DataFrame(rows)
D.to_csv(os.path.join(CACHE, f"fit_tilt12{TAG}.csv" if SYNTH == "male_lip" else f"fit_tilt12_{SYNTH}.csv"), index=False)
pd.set_option("display.width", 200)
cols = ["model", "shared", "new_person", "own", "null", "model_alpha", "shared_alpha"]
for ts, name in ((6, "session 6: words not in 1-5"), (7, "session 7: the words of 1-5 again")):
    d = D[D.session == ts]
    print(f"\nR^2 (%) of the measured 0.3-2 Hz reading, {name} (mean over people)")
    print((d.groupby("sensor")[cols].mean() * 100).round(1).to_string())
    print("people up over the model: shared", d.assign(u=d.shared > d.model).groupby("sensor").u.sum().to_dict(),
          " new person", d.assign(u=d.new_person > d.model).groupby("sensor").u.sum().to_dict())

if SYNTH != "male_lip" or RATES:
    raise SystemExit(0)
json.dump({
    "note": "accel/tools/gyrofit/fit_tilt12.py: each board's turn in degrees per unit change of each articulator from the "
            "engine's NEUTRAL, about the head's forward axis (x) and lateral axis (z); shared by the five people of "
            "data/hybrid_accel_5ch_emg_6ch, fitted to the accelerometers' 0.3-2 Hz band on top of LIP_TILT and the jaw's "
            "turns. docs/accel.md 14.8. Regenerate, never edit.",
    "articulators": CAND,
    "sensors": {sn: {"x": {a: round(float(np.degrees(gains[sn][k, 0])), 3) for k, a in enumerate(CAND)},
                     "z": {a: round(float(np.degrees(gains[sn][k, 1])), 3) for k, a in enumerate(CAND)}} for sn in SENS},
}, open(OUT, "w", encoding="utf-8"), indent=1)
print("\nwrote", OUT)
own_table = {p: {sn: {"x": {a: round(float(np.degrees(owns[p][sn][k, 0])), 3) for k, a in enumerate(CAND)},
                      "z": {a: round(float(np.degrees(owns[p][sn][k, 1])), 3) for k, a in enumerate(CAND)}} for sn in SENS}
             for p in people}
for p in people:
    out_p = os.path.join(CACHE, f"articTilt_{p}.json")
    json.dump({
        "note": f"accel/tools/gyrofit/fit_tilt12.py: {p}'s own board tilt, fitted as articTilt.generated.json is but to "
                f"{p}'s word trials of sessions 1-5 only (ridge per sensor in ridge). For synth-batch.ts --tilt-table.",
        "subject": p,
        "ridge": {sn: owns[p][sn + "_rho"] for sn in SENS},
        "articulators": CAND,
        "sensors": own_table[p],
    }, open(out_p, "w", encoding="utf-8"), indent=1)
    print("wrote", out_p)
json.dump({
    "note": "accel/tools/gyrofit/fit_tilt12.py: each participant's own board tilt (results/gyrofit/articTilt_<person>.json's "
            "sensors), fitted as articTilt.generated.json is but to that person's word trials of sessions 1-5 only; "
            "the page's choice of whose tilt. docs/accel.md 14.8. Regenerate, never edit.",
    "articulators": CAND,
    "people": own_table,
}, open(OUT_PEOPLE, "w", encoding="utf-8"), indent=1)
print("wrote", OUT_PEOPLE)
