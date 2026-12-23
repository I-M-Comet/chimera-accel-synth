"""A two-layer KAN for the boards' tilt (docs/accel.md 14.8, after fit_filter.py): is a second layer, which lets the
articulators act together (the Kolmogorov-Arnold form), better than the one-layer curves the synthesizer uses?

fit_filter.py's model, 13 articulators, synth-time filter +-80 ms, the shift straight, all on 0.3-20 Hz, per person and
sensor, with the tilt's curves (one layer, [13 -> 2]: theta_j = sum_k phi_jk(a_k)) replaced by two layers [13 -> H -> 2]:
  h_q = sum_k phi_qk(a_k) + b_q              phi: the same natural cubic splines (spline_basis.py), so linear in them
  theta_j = sum_q Phi_jq(z_q),  z_q = (h_q - mu_q) / sd_q   (mu, sd fixed at the start)
  Phi(z) = c z + sum_m d_m exp(-((z - c_m) / w)^2)          8 Gaussian bumps on [-2.5, 2.5] (as FastKAN), straight beyond
and the filter's straight taps and the shift added as before. The articulators are taken raw; each trial's smoothing
(12 Hz in synth time), band-pass and window are one fixed matrix per trial (exactly the fits' filters: they are
linear), so the model is trained through them. Trained by Adam on the sum over sensors of SSE / sum(meas^2), every
sensor its own network.
  L1      the one-layer model in closed form (fit_filter.py's, ridge chosen by leaving one session of 1-5 out)
  L1-gd   control: the same one layer trained by the same Adam and early stopping from L1 (H = 2, Phi straight)
  KAN2-H  two layers, H hidden; starts at L1 (two hidden units carry L1's curves, Phi straight; the rest start at 0)
Early stopping: trained on sessions 1-4 from L1 fitted on 1-4, the step with the least session-5 error chosen per
sensor; then trained on 1-5 from L1 on 1-5 to those steps, scored on sessions 6 and 7 in three bands. The null (another
word's articulators) is trained the same way to the same steps.
-> <CACHE>/fit_kan2.csv, fit_kan2_steps.csv
    python fit_kan2.py   (PEOPLE=HHJ STEPS=300: a quick look; with PEOPLE the csvs get _<people>, and MERGE=1
                          python fit_kan2.py puts those together and prints the tables)"""
import glob
import os
import time
import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, sosfiltfilt

from paths import CACHE  # noqa: E402  (puts accel/tools on the path)
import compare as C  # noqa: E402
import spline_basis as SB  # noqa: E402

FS = 111.0
SMOOTH = 12.0
CAND = ["jaw", "lipAp", "lipProt", "lipWidth", "labiodental", "tbX", "tbY", "ttX", "ttY", "ttCurl", "root", "larynx",
        "lateral"]
SENS = ["S1", "S2", "S3", "S4", "S5"]
K, NSEN = len(CAND), 5
BANDS = [(0.3, 2.0), (2.0, 20.0), (0.3, 20.0)]
FIT_BAND = 2
QS = np.linspace(0.05, 0.95, 7)
RHOS = [0.0, 1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0]
TAPS = (12, 24, 40, 60, 80)                       # ms each side, synth time
LAGS = [(m, sg) for m in range(len(TAPS)) for sg in (-1, 1)]
NL = len(LAGS) * K
VARIANTS = {"L1-gd": 2, "KAN2-4": 4, "KAN2-8": 8}   # name: hidden units
STEPS = int(os.environ.get("STEPS", 1500))
EVERY = 25
LR = float(os.environ.get("LR", 1e-2))
NR, CW = 8, 5.0 / 7                               # Gaussian bumps of Phi and their width
CENT = torch.linspace(-2.5, 2.5, NR, dtype=torch.float32)
torch.set_num_threads(int(os.environ.get("THREADS", 16)))
torch.manual_seed(0)

z = np.load(os.path.join(CACHE, "prep_artic.npz"), allow_pickle=True)
acc, reg, trial, subj, sess, content, lens = (z[k] for k in ("acc", "reg", "trial", "subj", "sess", "content", "lens"))
keys = list(z["keys"])
ix = [keys.index(k) for k in CAND]
N = len(lens)
offs = np.r_[0, np.cumsum(lens)]
people = sorted(set(subj))
TAG = ""
if os.environ.get("PEOPLE"):
    people = os.environ["PEOPLE"].split(",")
    TAG = "_" + "-".join(people)
MERGE = bool(os.environ.get("MERGE"))
if MERGE:
    people = []

zm = np.load(os.path.join(CACHE, "model_readings.npz"))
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
NF = SB.features(np.zeros((1, K)), spec).shape[1]
Ft = NF + NL                                      # the one layer's tilt columns: curves | taps

rng = np.random.default_rng(7)                    # fit_shift_spline.py's null partners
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
    A = reg[offs[i]:offs[i + 1]][:, ix].astype(float)
    if not null:
        return A
    j = partner[i]
    l0, l1 = trial[i]
    Aj = reg[offs[j]:offs[j + 1]][:, ix][trial[j, 0]:trial[j, 1]].astype(float)
    w = np.stack([np.interp(np.linspace(0, 1, l1 - l0), np.linspace(0, 1, len(Aj)), Aj[:, c]) for c in range(K)], 1)
    return np.concatenate([np.repeat(w[:1], l0, 0), w, np.repeat(w[-1:], len(A) - l1, 0)])


def shifted(A, L):
    if L == 0:
        return A
    if L > 0:
        return np.concatenate([A[L:], np.repeat(A[-1:], L, 0)])
    return np.concatenate([np.repeat(A[:1], -L, 0), A[:L]])


def lagged(A, i):
    return np.concatenate([shifted(A, sg * int(round(TAPS[m] / 1000 * FS * kall[i]))) for m, sg in LAGS], 1)


def tix(cols):
    return (cols[:, None] * 2 + np.arange(2)).ravel()


def dix(cols):
    return (cols[:, None] * 3 + np.arange(3)).ravel()


def fit_joint(T, rho):
    Att, Atd, Add = T["GG"], T["GD"], T["DD"]
    A = np.block([[Att + rho * np.trace(Att) / len(Att) * np.eye(len(Att)), Atd],
                  [Atd.T, Add + rho * np.trace(Add) / len(Add) * np.eye(len(Add))]])
    th = np.linalg.solve(A, np.r_[T["bG"], T["bD"]]) if rho else np.linalg.lstsq(A, np.r_[T["bG"], T["bD"]], rcond=None)[0]
    return th[:len(Att)], th[len(Att):]


def sse(T, g, d):
    return (T["rr"] - 2 * g @ T["bG"] + g @ T["GG"] @ g - 2 * d @ T["bD"] + 2 * g @ T["GD"] @ d + d @ T["DD"] @ d)


def add(a, b):
    return {k: a[k] + b[k] for k in a}


# ---------------------------------------------------------------- the model, every sensor its own, batched over sensors
class Net:
    """theta (degrees, per sensor x 2 axes) = sum_q Phi_jq(z_q) + taps; shift (mm per unit) straight. Each tensor is
    scale * a free tensor, so Adam's step is relative to the tensor's size"""

    def __init__(self, H, g, d, Fs_train):
        """g [S, Ft, 2] degrees, d [S, K, 3] mm: L1's; Fs_train: the training trials' raw curve features to set mu, sd"""
        self.H = H
        g = torch.tensor(g, dtype=torch.float32)
        d = torch.tensor(d, dtype=torch.float32)
        gc, gl = g[:, :NF], g[:, NF:]
        sW = gc.pow(2).mean((1, 2), keepdim=True).sqrt()
        W1 = torch.zeros(NSEN, NF, H)
        W1[:, :, :2] = gc
        if H > 2:
            W1[:, :, 2:] = torch.randn(NSEN, NF, H - 2) * sW
        h = torch.einsum("tf,sfh->tsh", Fs_train, W1)
        mu, sd = h.mean(0), h.std(0) + 1e-9
        self.mu, self.sd = mu, sd                 # [S, H]
        Cl = torch.zeros(NSEN, 2, H)
        Cl[:, 0, 0], Cl[:, 1, 1] = sd[:, 0], sd[:, 1]
        sC = sd[:, :2].mean(1).view(NSEN, 1, 1)
        sL = gl.pow(2).mean((1, 2), keepdim=True).sqrt()
        sD = d.pow(2).mean((1, 2), keepdim=True).sqrt()
        self.scale = {"W1": sW, "b1": sd.mean(1, keepdim=True), "C": sC, "D": sC.view(NSEN, 1, 1, 1),
                      "WL": sL, "DS": sD}
        init = {"W1": W1, "b1": torch.zeros(NSEN, H), "C": Cl, "D": torch.zeros(NSEN, 2, H, NR), "WL": gl, "DS": d}
        self.p = {k: (v / self.scale[k]).clone().requires_grad_(True) for k, v in init.items()}
        self.free = ["W1", "b1", "C", "WL", "DS"] + (["D"] if H > 2 else [])

    def get(self, k):
        return self.p[k] * self.scale[k]

    def pred(self, b, band):
        """mg [n, W, S, 3] for bucket b in band"""
        F, M = b["F"], b["M"][band]
        h = torch.einsum("ntf,sfh->ntsh", F, self.get("W1")) + self.get("b1")
        zq = (h - self.mu) / self.sd
        th = torch.einsum("ntsh,sjh->ntsj", zq, self.get("C"))
        if self.H > 2:
            ph = torch.exp(-((zq.unsqueeze(-1) - CENT) / CW) ** 2)
            th = th + torch.einsum("ntshm,sjhm->ntsj", ph, self.get("D"))
        n, T = F.shape[:2]
        thf = torch.bmm(M, th.reshape(n, T, NSEN * 2)).view(n, -1, NSEN, 2)
        thf = thf + torch.einsum("nwl,slj->nwsj", b["Lg"][band], self.get("WL"))
        sh = torch.einsum("nwk,skc->nwsc", b["Fd"][band], self.get("DS"))
        return (torch.einsum("nsdj,nwsj->nwsd", b["V"], thf) * (np.pi / 180)
                + torch.einsum("nsdc,nwsc->nwsd", b["U"], sh) * 1e-3)

    def sse(self, buckets, band):
        """per sensor: sum of squared error (mg^2)"""
        out = torch.zeros(NSEN)
        for b in buckets:
            out = out + ((b["r"][band] - self.pred(b, band)) ** 2).sum((0, 1, 3))
        return out

    def snap(self):
        return {k: v.detach().clone() for k, v in self.p.items()}

    def load(self, s, snap):
        with torch.no_grad():
            for k in self.p:
                self.p[k][s] = snap[k][s]


def yy(buckets, band):
    return sum((b["mb"][band] ** 2).sum((0, 1, 3)) for b in buckets)


def train(net, buckets, val, steps, stop=None):
    """Adam on sum_s SSE_s / YY_s; val: buckets whose per-sensor error is recorded every EVERY steps (-> best steps);
    stop: per sensor, the step to keep (its parameters are taken there)"""
    opt = torch.optim.Adam([net.p[k] for k in net.free], lr=LR)
    Y = yy(buckets, FIT_BAND)
    hist, keep = [], net.snap()
    if val is not None:
        with torch.no_grad():
            hist.append((0, net.sse(val, FIT_BAND).numpy()))
    for step in range(1, steps + 1):
        opt.zero_grad()
        loss = (net.sse(buckets, FIT_BAND) / Y).sum()
        loss.backward()
        opt.step()
        if val is not None and step % EVERY == 0:
            with torch.no_grad():
                hist.append((step, net.sse(val, FIT_BAND).numpy()))
        if stop is not None and (stop == step).any():
            now = net.snap()
            for s in np.flatnonzero(stop == step):
                for k in keep:
                    keep[k][s] = now[k][s]
    if stop is not None:
        for s in range(NSEN):
            net.load(s, keep)
    return hist


# ---------------------------------------------------------------- per person
rows, step_rows = [], []
t_start = time.time()
for p in people:
    idx_p = np.flatnonzero(subj == p)
    S_ne = {}                                     # (null, sensor, session): the one layer's normal equations
    data = {False: {}, True: {}}                  # null -> session -> list of per-trial dicts
    for i in idx_p:
        se = int(sess[i])
        l0, l1 = trial[i]
        Tn = int(lens[i])
        bands = [FIT_BAND] if se <= 5 else list(range(len(BANDS)))
        a_raw = acc[offs[i]:offs[i + 1]].astype(float)
        y = Y_cat[offs[i]:offs[i + 1]].astype(float)
        Ms, mbs, rs = {}, {}, {}
        for b in bands:
            lo, hi = BANDS[b]
            Ms[b] = C.bandpass(lowpass(np.eye(Tn), SMOOTH / kall[i]), FS, lo, hi)[l0:l1]
            mbs[b] = C.bandpass(a_raw, FS, lo, hi)[l0:l1] * 1000.0
            rs[b] = mbs[b] - C.bandpass(y, FS, lo, hi)[l0:l1] * 1000.0
        for null in (False, True):
            A = artics(i, null)
            F, Lag = SB.features(A, spec), lagged(A, i)
            fdl = lowpass(A, SMOOTH / kall[i])
            Lg, Fd = {}, {}
            for b in bands:
                lo, hi = BANDS[b]
                Lg[b] = Ms[b] @ Lag
                Fd[b] = d2(C.bandpass(fdl, FS, lo, hi))[l0:l1]
            f = np.concatenate([Ms[FIT_BAND] @ F, Lg[FIT_BAND]], 1)
            if i == idx_p[0] and not null:        # the matrix is the fits' filter
                ref = C.bandpass(lowpass(np.concatenate([F, Lag], 1), SMOOTH / kall[i]), FS, *BANDS[FIT_BAND])[l0:l1]
                assert np.abs(f - ref).max() <= 1e-9 * max(1.0, np.abs(ref).max()), np.abs(f - ref).max()
            fa, r = Fd[FIT_BAND], rs[FIT_BAND]
            Gtt, Gtd, Gdd = f.T @ f, f.T @ fa, fa.T @ fa
            bG = np.einsum("tk,tsd,sdj->skj", f, r, V[i])
            bD = np.einsum("tk,tsd,sdc->skc", fa, r, U[i])
            for s in range(NSEN):
                e = dict(GG=np.einsum("kl,jm->kjlm", Gtt, PVV[i, s]).reshape(2 * Ft, 2 * Ft),
                         GD=np.einsum("kl,jc->kjlc", Gtd, PVU[i, s]).reshape(2 * Ft, 3 * K),
                         DD=np.einsum("kl,ce->kcle", Gdd, PUU[i, s]).reshape(3 * K, 3 * K),
                         bG=bG[s].reshape(-1), bD=bD[s].reshape(-1), rr=(r[:, s] ** 2).sum(), yy=(mbs[FIT_BAND][:, s] ** 2).sum())
                key = (null, s, se)
                S_ne[key] = e if key not in S_ne else add(S_ne[key], e)
            data[null].setdefault(se, []).append(dict(F=F, M=Ms, Lg=Lg, Fd=Fd, r=rs, mb=mbs, V=V[i], U=U[i], T=Tn))
    print(f"{p}: data in {time.time() - t_start:.0f} s", flush=True)

    def buckets(null, ses):
        """the trials of sessions ses as padded tensors: those up to 400 samples together, longer ones alone"""
        out = []
        for se in ses:
            tr = data[null][se]
            groups = [[t for t in tr if t["T"] <= 400]] + [[t] for t in tr if t["T"] > 400]
            for g in groups:
                if not g:
                    continue
                Tp = max(t["T"] for t in g)
                bands = list(g[0]["M"])
                Wp = {b: max(len(t["r"][b]) for t in g) for b in bands}
                pad = lambda x, n0, n1=None: np.pad(x, [(0, n0 - x.shape[0])] + ([(0, n1 - x.shape[1])] if n1 else [])
                                                    + [(0, 0)] * (x.ndim - (2 if n1 else 1)))
                f32 = lambda x: torch.tensor(np.stack(x), dtype=torch.float32)
                out.append(dict(
                    F=f32([pad(t["F"], Tp) for t in g]),
                    M={b: f32([pad(t["M"][b], Wp[b], Tp) for t in g]) for b in bands},
                    Lg={b: f32([pad(t["Lg"][b], Wp[b]) for t in g]) for b in bands},
                    Fd={b: f32([pad(t["Fd"][b], Wp[b]) for t in g]) for b in bands},
                    r={b: f32([pad(t["r"][b], Wp[b]) for t in g]) for b in bands},
                    mb={b: f32([pad(t["mb"][b], Wp[b]) for t in g]) for b in bands},
                    V=f32([t["V"] for t in g]), U=f32([t["U"] for t in g])))
        return out

    B = {null: {k: buckets(null, ses) for k, ses in (("1-4", [1, 2, 3, 4]), ("5", [5]), ("1-5", [1, 2, 3, 4, 5]),
                                                       ("6", [6]), ("7", [7]))} for null in (False, True)}
    Fs_tr = {(null, k): torch.tensor(np.concatenate([t["F"] for se in ses for t in data[null][se]]), dtype=torch.float32)
             for null in (False, True) for k, ses in (("1-4", [1, 2, 3, 4]), ("1-5", [1, 2, 3, 4, 5]))}

    # the one layer in closed form: ridge per sensor by leaving one of 1-5 out; fitted on 1-4 and on 1-5
    def total(null, s, ses):
        out = None
        for se in ses:
            out = dict(S_ne[null, s, se]) if out is None else add(out, S_ne[null, s, se])
        return out

    L1 = {}
    for s in range(NSEN):
        err = []
        for rho in RHOS:
            e = 0.0
            for k in range(1, 6):
                g, d = fit_joint(total(False, s, [j for j in range(1, 6) if j != k]), rho)
                e += sse(S_ne[False, s, k], g, d)
            err.append(e)
        rho = RHOS[int(np.argmin(err))]
        for null in (False, True):
            for k, ses in (("1-4", [1, 2, 3, 4]), ("1-5", [1, 2, 3, 4, 5])):
                g, d = fit_joint(total(null, s, ses), rho)
                L1[null, k, s] = (np.degrees(g.reshape(Ft, 2)), 1000 * d.reshape(K, 3), rho)

    def l1(null, k):
        return (np.stack([L1[null, k, s][0] for s in range(NSEN)]), np.stack([L1[null, k, s][1] for s in range(NSEN)]))

    def score(net, null, name, extra):
        with torch.no_grad():
            for ts in ("6", "7"):
                for b, band in enumerate(BANDS):
                    e, Y = net.sse(B[null][ts], b).numpy(), yy(B[null][ts], b).numpy()
                    for s in range(NSEN):
                        rows.append(dict(variant=name, subject=p, sensor=SENS[s], session=int(ts), band="%g-%g" % band,
                                         null=null, r2=1 - e[s] / Y[s], **extra))

    # L1 through this pipeline (H = 2, Phi straight, untrained): its scores must be the closed form's
    for null in (False, True):
        g, d = l1(null, "1-5")
        net = Net(2, g, d, Fs_tr[null, "1-5"])
        score(net, null, "L1", {})
        if not null:                               # check against the closed form on session 6, 0.3-20 Hz
            with torch.no_grad():
                e = net.sse(B[False]["6"], FIT_BAND).numpy()
            for s in range(NSEN):
                gg, dd = np.radians(L1[False, "1-5", s][0]).reshape(-1), L1[False, "1-5", s][1].reshape(-1) / 1000
                ref = sse(S_ne[False, s, 6], gg, dd) if (False, s, 6) in S_ne else None
                if ref is not None:
                    assert abs(e[s] - ref) <= 2e-3 * ref, (p, s, e[s], ref)
    # (S_ne has sessions 6 and 7 too: they were summed with the others above)

    for name, H in VARIANTS.items():
        t0 = time.time()
        g, d = l1(False, "1-4")
        net = Net(H, g, d, Fs_tr[False, "1-4"])
        hist = train(net, B[False]["1-4"], B[False]["5"], STEPS)
        steps_ = np.array([h[0] for h in hist])
        val = np.stack([h[1] for h in hist])      # [checks, S]
        best = steps_[val.argmin(0)]
        for s in range(NSEN):
            step_rows.append(dict(variant=name, subject=p, sensor=SENS[s], best_step=int(best[s]),
                                  val_gain=float(1 - val[:, s].min() / val[0, s])))
        for null in (False, True):
            g, d = l1(null, "1-5")
            net = Net(H, g, d, Fs_tr[null, "1-5"])
            train(net, B[null]["1-5"], None, int(best.max()), stop=best)
            score(net, null, name, {})
        print(f"{p} {name}: best steps {best.tolist()}, session-5 error {(1 - val.min(0) / val[0]).round(4).tolist()} "
              f"below L1's, {time.time() - t0:.0f} s", flush=True)
    del data, B, Fs_tr, S_ne

if MERGE:
    D = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(CACHE, "fit_kan2_*.csv")))
                   if not f.endswith("_steps.csv") and "_steps_" not in f])
    St = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(CACHE, "fit_kan2_steps_*.csv")))])
    D.to_csv(os.path.join(CACHE, "fit_kan2.csv"), index=False)
    St.to_csv(os.path.join(CACHE, "fit_kan2_steps.csv"), index=False)
else:
    D, St = pd.DataFrame(rows), pd.DataFrame(step_rows)
    D.to_csv(os.path.join(CACHE, f"fit_kan2{TAG}.csv"), index=False)
    St.to_csv(os.path.join(CACHE, f"fit_kan2_steps{TAG}.csv"), index=False)
pd.set_option("display.width", 220)
order = ["L1", *VARIANTS]
for ts, nm in ((6, "session 6: new words"), (7, "session 7: the words of 1-5 again")):
    d = D[D.session == ts]
    tab = d.pivot_table(index="variant", columns=["band", "null"], values="r2").loc[order] * 100
    w = d[d.band == "0.3-20"].pivot_table(index="variant", columns="null", values="r2").loc[order] * 100
    tab[("0.3-20", "R2-null")] = w[False] - w[True]
    cell = lambda v: d[(d.variant == v) & ~d.null & (d.band == "0.3-20")].set_index(["sensor", "subject"]).r2
    tab[("0.3-20", "cells>L1")] = [int((cell(v) > cell("L1")).sum()) for v in order]
    print(f"\nR^2 (%), {nm}, mean of {len(cell('L1'))} person x sensor cells (null = another word's articulators)")
    print(tab.round(2).to_string())
print("\nsteps chosen on session 5 (median, cells at 0) and its error below L1's (median %):")
print(St.groupby("variant").agg(median_step=("best_step", "median"), at_0=("best_step", lambda x: int((x == 0).sum())),
                                val_gain=("val_gain", lambda x: round(100 * x.median(), 2))).to_string())
print(f"done in {time.time() - t_start:.0f} s")
