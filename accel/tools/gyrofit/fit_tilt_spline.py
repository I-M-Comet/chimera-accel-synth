"""A one-layer KAN for the board tilt (docs/accel.md 14.8): fit_tilt12.py's model with each articulator's straight
gain replaced by a spline of its value. The board turns by
  d_j(t) = sum_k phi_kj(a_k(t))      (j = about the head's forward axis x and lateral axis z),
phi_kj = c_kj0 a_k + sum_m c_kjm N_m(a_k): a natural cubic spline (straight beyond its end knots) on knots at
quantiles of a_k over the fitting trials. The reading still moves by R M d, so the model stays linear in the c's and
is fitted exactly as fit_tilt12.py fits G (ridge least squares on the 0.3-2 Hz residual of the current model,
sessions 1-5, ridge chosen by leaving one session out), scored on sessions 6 (new words) and 7 (the words of
1-5 again) as R^2 against the measured energy. Bases compared:
  linear  a_k only: fit_tilt12.py's model (its shared and own R^2, as a check),
  ns3     5 knots: a_k + 3 curved terms per articulator,
  ns5     7 knots: a_k + 5 (about a KAN's usual 5-interval cubic grid),
  +env    the same and one column more, the same for every word: 1 over the speech span (compare.py's), 0 outside
          (a posture held while speaking; what of a curve's gain any word's timing alone gives).
The basis is spline_basis.py's; its curved terms are scaled to a_k's spread so one ridge suits all. A null (another word's articulators, as
fit_tilt12.py) says how much any basis gets from no word information.

The first run caches each trial's residual (measured - current model, 0.3-2 Hz, mg) and its R M to
<CACHE>/tilt_resid.npz; later runs only fit. Writes <CACHE>/fit_tilt_spline.csv (per basis, sensor, person, session)
and <CACHE>/fit_tilt_spline_phi.npz (each own fit's phi curves).
    python fit_tilt_spline.py"""
import os
import numpy as np
import pandas as pd

from paths import RESULTS, CACHE, SYNTHS, TRIALS, TAG, FRAC  # noqa: E402  (puts accel/tools on the path)
import compare as C  # noqa: E402
import spline_basis as SB  # noqa: E402

FS = 111.0
LO, HI = 0.3, 2.0
CAND = ["jaw", "lipAp", "lipProt", "lipWidth", "labiodental", "tbX", "tbY", "ttX", "ttY", "ttCurl", "root", "larynx"]
SENS = ["S1", "S2", "S3", "S4", "S5"]
K, J = len(CAND), 2
BASES = {"linear": None, "ns3": np.linspace(0.05, 0.95, 5), "ns5": np.linspace(0.05, 0.95, 7),
         "linear+env": None, "ns5+env": np.linspace(0.05, 0.95, 7)}
RHOS_LIN = [0.0, 1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.3]      # fit_tilt12.py's, so `linear` reproduces it
RHOS_SPL = RHOS_LIN + [1.0, 3.0]

z = np.load(os.path.join(CACHE, f"prep_artic{TAG}.npz"), allow_pickle=True)
acc, reg, trial, subj, sess, content, lens = (z[k] for k in ("acc", "reg", "trial", "subj", "sess", "content", "lens"))
keys = list(z["keys"])
ix = [keys.index(k) for k in CAND]
N = len(lens)
offs = np.r_[0, np.cumsum(lens)]
wl = trial[:, 1] - trial[:, 0]
woffs = np.r_[0, np.cumsum(wl)]
_tri = pd.read_csv(TRIALS)
_tri = _tri[_tri.kind == "word"].drop_duplicates(["subject", "session", "number"]).set_index(["subject", "session", "number"])
_meta = np.load(os.path.join(CACHE, "meas.npz"), allow_pickle=True)["meta"]
span = np.array([[int(round(_tri.loc[(m[0], int(m[1]), int(m[2]))].meas_start_s * FS)),
                  int(round(_tri.loc[(m[0], int(m[1]), int(m[2]))].meas_end_s * FS))] for m in _meta[:N]])

RES = os.path.join(CACHE, f"tilt_resid{TAG}.npz")
if not os.path.exists(RES):
    tri = pd.read_csv(TRIALS)
    tri = tri[tri.kind == "word"].drop_duplicates(["subject", "session", "number"]).set_index(["subject", "session", "number"])
    meta = np.load(os.path.join(CACHE, "meas.npz"), allow_pickle=True)["meta"]
    syn = C.Rates([f"{RESULTS}/synth/{s}" for s in SYNTHS], FS, (0.3, 20.0), FRAC, 0.3)
    axes0 = syn.syns[0].axes0
    UP = np.array([0.0, 1.0, 0.0])
    Msens = np.stack([np.cross(axes0[:, c], UP) for c in range(3)], 1)[:, :, [0, 2]]
    r_all, V_all, yy_all = [], [], []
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
        y = np.einsum("tsc,sdc->tsd", one.readings(cont, cs + (t - cb - tr.fit_shift_s) / k, k), R)
        l0, l1 = trial[i]
        mb = C.bandpass(a_raw, FS, LO, HI)[l0:l1] * 1000.0
        yb = C.bandpass(y, FS, LO, HI)[l0:l1] * 1000.0
        r_all.append((mb - yb).astype(np.float32))
        V_all.append(np.einsum("sdc,scj->sdj", R, Msens) * 1000.0)
        yy_all.append((mb ** 2).sum((0, 2)))
        if i % 700 == 0:
            print("residuals", i, "of", N, flush=True)
    np.savez_compressed(RES, r=np.concatenate(r_all), V=np.array(V_all), yy=np.array(yy_all))
zr = np.load(RES)
r_cat, V, yy = zr["r"].astype(float), zr["V"], zr["yy"]
assert len(r_cat) == woffs[-1] and len(V) == N
rr = np.array([(r_cat[woffs[i]:woffs[i + 1]] ** 2).sum((0, 2)) for i in range(N)])        # [N, 5]
P = np.einsum("isdj,isdk->isjk", V, V)                                                     # [N, 5, J, J]

rng = np.random.default_rng(7)                       # fit_tilt12.py's null partners
partner = np.empty(N, int)
for i in range(N):
    while True:
        j = int(rng.integers(N))
        if content[j] != content[i]:
            break
    partner[i] = j

train = sess <= 5
win = np.concatenate([np.arange(trial[i, 0], trial[i, 1]) + offs[i] for i in np.flatnonzero(train)])
A_train = reg[win][:, ix].astype(float)               # the fitting trials' articulator values


def make_basis(qs):
    return SB.make_basis(A_train, qs)


features = SB.features


people = sorted(set(subj))
groups = [(p, s) for p in people for s in range(1, 8)]
gi = {g: np.flatnonzero((subj == g[0]) & (sess == g[1])) for g in groups}


def sums(spec, null=False, env=False):
    """per sensor and (person, session): the normal equations' A [FJ, FJ], b [FJ], and rr, yy"""
    X = []
    for i in range(N):
        f = features(reg[offs[i]:offs[i + 1]][:, ix].astype(float), spec)
        if env:
            e = np.zeros((len(f), 1))
            e[span[i, 0]:span[i, 1]] = 1.0
            f = np.concatenate([f, e], 1)
        f = C.bandpass(f, FS, LO, HI)
        X.append(f[trial[i, 0]:trial[i, 1]])
    if null:
        X = [np.stack([np.interp(np.linspace(0, 1, wl[i]), np.linspace(0, 1, wl[partner[i]]), X[partner[i]][:, c])
                       for c in range(X[partner[i]].shape[1])], 1) for i in range(N)]
    F = X[0].shape[1]
    S = {}
    for g in groups:
        idx = gi[g]
        G = np.array([X[i].T @ X[i] for i in idx])                                              # [n, F, F]
        W = np.array([np.einsum("tf,tsd->sfd", X[i], r_cat[woffs[i]:woffs[i + 1]]) for i in idx])  # [n, 5, F, 3]
        Bm = np.einsum("isfd,isdj->isfj", W, V[idx])                                            # [n, 5, F, J]
        for s in range(5):
            S[s, g] = (np.einsum("ikl,ijm->kjlm", G, P[idx, s]).reshape(F * J, F * J),
                       Bm[:, s].sum(0).reshape(F * J), rr[idx, s].sum(), yy[idx, s].sum())
    return S, F


def fit(S, s, gs, rho):
    A = sum(S[s, g][0] for g in gs)
    b = sum(S[s, g][1] for g in gs)
    lam = rho * np.trace(A) / len(b)
    try:
        return np.linalg.solve(A + lam * np.eye(len(b)), b)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A + lam * np.eye(len(b)), b, rcond=None)[0]


def sse(S, s, gs, c):
    return sum(S[s, g][2] - 2 * c @ S[s, g][1] + c @ S[s, g][0] @ c for g in gs)


def choose_rho(S, s, ps, RHOS):
    err = [sum(sse(S, s, [(p, k) for p in ps], fit(S, s, [(p, j) for p in ps for j in range(1, 6) if j != k], rho))
               for k in range(1, 6)) for rho in RHOS]
    return RHOS[int(np.argmin(err))]


rows, phis = [], {}
for name, qs in BASES.items():
    spec = make_basis(qs)
    env = name.endswith("+env")
    S, F = sums(spec, env=env)
    Sn, _ = sums(spec, null=True, env=env)
    print(f"\n{name}: {F} features ({F // K if F % K == 0 else F / K:.1f} per articulator); knots per articulator:",
          {CAND[c]: len(xi) for c, (xi, _) in enumerate(spec)} if qs is not None else "-", flush=True)
    for s, sn in enumerate(SENS):
        tr_all = [(p, j) for p in people for j in range(1, 6)]
        RHOS = RHOS_LIN if qs is None else RHOS_SPL
        rho = choose_rho(S, s, people, RHOS)
        cs = fit(S, s, tr_all, rho)
        cn = fit(Sn, s, tr_all, rho)
        for p in people:
            rho_p = choose_rho(S, s, [p], RHOS)
            co = fit(S, s, [(p, j) for j in range(1, 6)], rho_p)
            con = fit(Sn, s, [(p, j) for j in range(1, 6)], rho_p)
            phis[name, p, sn] = co
            for ts in (6, 7):
                g = [(p, ts)]
                y_ = S[s, (p, ts)][3]
                rows.append(dict(basis=name, sensor=sn, subject=p, session=ts, rho=rho, rho_own=rho_p,
                                 model=1 - S[s, (p, ts)][2] / y_, shared=1 - sse(S, s, g, cs) / y_,
                                 own=1 - sse(S, s, g, co) / y_, null=1 - sse(Sn, s, g, cn) / y_,
                                 own_null=1 - sse(Sn, s, g, con) / y_))
    np.savez(os.path.join(CACHE, f"fit_tilt_spline_phi{TAG}.npz"),
             **{f"{n}|{p}|{sn}": c for (n, p, sn), c in phis.items()},
             **{f"knots|{name}|{CAND[c]}": xi for c, (xi, _) in enumerate(spec)},
             **{f"scale|{name}|{CAND[c]}": sc for c, (_, sc) in enumerate(spec)})

D = pd.DataFrame(rows)
D.to_csv(os.path.join(CACHE, f"fit_tilt_spline{TAG}.csv"), index=False)
pd.set_option("display.width", 200)
cols = ["model", "shared", "own", "null", "own_null"]
for ts, nm in ((6, "session 6: new words"), (7, "session 7: the words of 1-5 again")):
    d = D[D.session == ts]
    print(f"\nR^2 (%) of the measured 0.3-2 Hz reading, {nm}, mean of 25 person x sensor cells")
    print((d.groupby("basis", sort=False)[cols].mean() * 100).round(2).to_string())
    print("own by sensor:\n", (d.pivot_table(index="sensor", columns="basis", values="own", sort=False) * 100).round(1).to_string())
    print("own by person:\n", (d.pivot_table(index="subject", columns="basis", values="own", sort=False) * 100).round(1).to_string())
    lin = d[d.basis == "linear"].set_index(["sensor", "subject"]).own
    for b in BASES:
        if b != "linear":
            o = d[d.basis == b].set_index(["sensor", "subject"]).own
            print(f"  {b} own above linear own in {(o > lin).sum()} of 25 cells")
old = pd.read_csv(os.path.join(CACHE, f"fit_tilt12{TAG}.csv"))
for ts in (6, 7):
    print(f"check, session {ts}: fit_tilt12.py shared {100 * old[old.session == ts].shared.mean():.2f}, "
          f"own {100 * old[old.session == ts].own.mean():.2f}")
