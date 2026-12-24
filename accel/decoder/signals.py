"""The synthetic recordings that stand in for the replaced words (accel/decoder/README.md): one person, one test
session, a % of the training words recorded.

 1. the person's own tilt and shift (tools/gyrofit/fit_filter.py's "13 synth80": each articulator's curve, a filter
    in the synthesis's time, a straight shift; 0.3-20 Hz) fitted on those recorded words alone, the ridge by
    leaving a fifth of them out.
 2. each replaced word borrows a recorded word's timing (its onset, length and fitted re-timing) and its boards'
    rest gravity: nothing of the replaced word's own recording is read. Every recorded word lends equally often.
 3. the model's readings of the replaced word at that timing with the fitted tilt and shift added (the fit's
    linear form, which the re-synthesis matches: docs/accel.md 14.8), as `clean`; and as `noisy` with what the model
    leaves of the lending word's recording, its phases drawn at random (the same for all channels) so that its
    spectrum, the channels' covariance and its loudness over time stay but its movements do not.
 4. the decoder's input format (common.prepare), as the recordings.
With a = 100 nothing is replaced: every training word is synthesized beside its recording (train.py's real100_synth),
the fit on all of them, no word on its own recording's timing.
-> <results>/decoder/signals/<person>_s<test>_a<a>.npz: words (0-599), donor (the lending word), clean, noisy
   [words, 300, 15]; and <results>/decoder/calibration.csv, R^2 of the fit on the test session's recordings (a report:
   nothing is chosen by it).
With --new, the test session's 100 words instead, for train.py's synth_new: the same fit, their timing borrowed from
the same recorded training words, nothing of their own recordings read. -> <person>_s<test>_a<a>_new.npz
    python accel/decoder/signals.py --tests 6 --shares 25 [--new] [--people HHJ ...]"""
import argparse
import csv
import json
import os

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfiltfilt

from common import BROKEN, OUT, PEOPLE, SHARES, SPLITS, load_words, prepare, recordings
from paths import ARTIC, FRAC, RESULTS, TRIALS
import compare as C
import spline_basis as SB

FS = 111.0
SMOOTH = 12.0
ARTICS = ["jaw", "lipAp", "lipProt", "lipWidth", "labiodental", "tbX", "tbY", "ttX", "ttY", "ttCurl", "root", "larynx",
          "lateral"]
LAGS = [sg * ms for ms in (12, 24, 40, 60, 80) for sg in (-1, 1)]      # ms, synth time
BANDS = [(0.3, 2.0), (2.0, 20.0), (0.3, 20.0)]
RIDGES = [1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
SPIKE_SAFE = "prep_artic"              # the fit and the noise use the recordings with read glitches replaced


def lowpass(x, hi):
    if hi >= 0.45 * FS:
        return x
    n = int(2 * FS)
    p = np.concatenate([np.repeat(x[:1], n, 0), x, np.repeat(x[-1:], n, 0)])
    return sosfiltfilt(butter(2, hi, btype="low", fs=FS, output="sos"), p, axis=0)[n:-n]


def d2(x):
    return np.gradient(np.gradient(x, 1 / FS, axis=0), 1 / FS, axis=0)


def shifted(A, L):
    if L == 0:
        return A
    if L > 0:
        return np.concatenate([A[L:], np.repeat(A[-1:], L, 0)])
    return np.concatenate([np.repeat(A[:1], -L, 0), A[:L]])


class Engine:
    """the engine's articulators and the sensor model's readings of a word at any timing (as prep_artic.py and
    fit_shift_spline.py time them)"""

    def __init__(self):
        self.syn = C.Rates([f"{RESULTS}/synth/male_lip"], FS, (0.3, 20.0), FRAC, 0.3)
        with open(f"{ARTIC}/index.json", encoding="utf-8") as f:
            self.index = json.load(f)
        self.col = [self.index["keys"].index(k) for k in ARTICS]
        self.artic = {}
        up = np.array([0.0, 1.0, 0.0])
        self.axes0 = self.syn.syns[0].axes0
        self.turn = np.stack([np.cross(self.axes0[:, c], up) for c in range(3)], 1)[:, :, [0, 2]]

    def articulators(self, word):
        if word not in self.artic:
            a = self.index["items"][word]
            A = np.fromfile(f"{ARTIC}/{a['file']}", "<f4").reshape(a["frames"], -1).astype(float)[:, self.col]
            self.artic[word] = (np.arange(len(A)) / a["fs"], A)
        return self.artic[word]

    def spoken(self, word):
        """the word's articulators while it is said, +-0.15 s, at its own rate: for the curves' knots"""
        t, A = self.articulators(word)
        _, s0, s1 = self.syn.natural(0, word)
        return A[(t >= s0 / FS - 0.15) & (t <= s1 / FS + 0.15)]

    def say(self, word, tm):
        """(articulators [n, 13], readings [n, 5, 3] mg, stretch k, mg per rad of tilt [5, 3, 2], mg per m/s^2 [5, 3, 3])"""
        nat, s0, s1 = self.syn.natural(0, word)
        k = (tm["m1"] - tm["m0"]) / max(1, s1 - s0) * tm["scale"]
        tau = (s0 + s1) / 2 / FS + (np.arange(tm["n"]) / FS - (tm["m0"] + tm["m1"]) / 2 / FS - tm["shift"]) / k
        t, A = self.articulators(word)
        A = np.stack([np.interp(tau, t, A[:, c]) for c in range(A.shape[1])], 1)
        R = np.array([C.rot_between(g, h) for g, h in zip(C.gravity_dirs(nat), tm["gravity"])])
        y = np.einsum("tsc,sdc->tsd", self.syn.syns[0].readings(word, tau, k), R) * 1000.0
        V = np.einsum("sdc,scj->sdj", R, self.turn) * 1000.0
        U = np.einsum("sdj,sjc->sdc", R, self.axes0) * 1000.0 / C.G
        return A, y, k, V, U


def columns(A, k, spec):
    """the tilt's columns (curves, then the filter's taps) and the shift's, smoothed as the paths are"""
    f = np.concatenate([SB.features(A, spec)] + [shifted(A, int(np.sign(ms)) * int(round(abs(ms) / 1000 * FS * k)))
                                                 for ms in LAGS], 1)
    return lowpass(f, SMOOTH / k), lowpass(A, SMOOTH / k)


def sums(eng, spec, trials, band):
    """the normal equations of the 5 sensors over these (word, timing, recording) trials in one band"""
    out = None
    for word, tm, rec in trials:
        A, y, k, V, U = eng.say(word, tm)
        f, a = columns(A, k, spec)
        w = slice(max(0, tm["m0"] - int(0.4 * FS)), min(tm["n"], tm["m1"] + int(0.4 * FS)))
        f = C.bandpass(f, FS, *band)[w]
        a = d2(C.bandpass(a, FS, *band))[w]
        m = C.bandpass(rec * 1000.0, FS, *band)[w]
        r = m - C.bandpass(y, FS, *band)[w]
        ff, fa, aa = f.T @ f, f.T @ a, a.T @ a
        nf, na = 2 * f.shape[1], 3 * a.shape[1]
        if out is None:
            out = dict(G=np.zeros((5, nf + na, nf + na)), b=np.zeros((5, nf + na)), rr=np.zeros(5), yy=np.zeros(5), nf=nf)
        for s in range(5):
            G = out["G"][s]
            G[:nf, :nf] += np.kron(ff, V[s].T @ V[s])
            x = np.kron(fa, V[s].T @ U[s])
            G[:nf, nf:] += x
            G[nf:, :nf] += x.T
            G[nf:, nf:] += np.kron(aa, U[s].T @ U[s])
            out["b"][s] += np.r_[(f.T @ r[:, s] @ V[s]).ravel(), (a.T @ r[:, s] @ U[s]).ravel()]
        out["rr"] += (r ** 2).sum((0, 2))
        out["yy"] += (m ** 2).sum((0, 2))
    return out


def solve(G, b, nf, rho):
    """ridge, scaled to the tilt's and the shift's block each"""
    D = np.r_[np.full(nf, np.trace(G[:nf, :nf]) / nf), np.full(len(b) - nf, np.trace(G[nf:, nf:]) / (len(b) - nf))]
    return np.linalg.solve(G + rho * np.diag(D), b)


def sse(T, s, c):
    return T["rr"][s] - 2 * c @ T["b"][s] + c @ T["G"][s] @ c


def fit(eng, spec, trials):
    """the person's coefficients per sensor [5, columns] and the ridges chosen"""
    parts = [sums(eng, spec, trials[j::5], BANDS[2]) for j in range(5)]
    nf = parts[0]["nf"]
    G, b = sum(p["G"] for p in parts), sum(p["b"] for p in parts)
    coef, ridge = [], []
    for s in range(5):
        err = [sum(sse(p, s, solve(G[s] - p["G"][s], b[s] - p["b"][s], nf, rho)) for p in parts) for rho in RIDGES]
        ridge.append(RIDGES[int(np.argmin(err))])
        coef.append(solve(G[s], b[s], nf, ridge[-1]))
    return np.array(coef), ridge


def predict(eng, spec, coef, word, tm):
    """the person's synthetic recording of the word at this timing, [n, 5, 3] in g"""
    A, y, k, V, U = eng.say(word, tm)
    f, a = columns(A, k, spec)
    nf = 2 * f.shape[1]
    a = d2(a)
    for s in range(5):
        y[:, s] += f @ coef[s][:nf].reshape(-1, 2) @ V[s].T + a @ coef[s][nf:].reshape(-1, 3) @ U[s].T
    return y / 1000.0


def scramble(r, rng):
    """noise like the residual r [n, 5, 3]: its spectrum, channel covariance and loudness over time, not its movements"""
    n = len(r)
    x = (r - r.mean(0)).reshape(n, -1)
    e = np.sqrt(uniform_filter1d(((x / (x.std(0) + 1e-12)) ** 2).mean(1), int(0.25 * FS), mode="nearest") + 1e-12)[:, None]
    F = np.fft.rfft(x / e, axis=0)
    ph = np.exp(2j * np.pi * rng.random(len(F)))[:, None]
    ph[0] = 1
    if n % 2 == 0:
        ph[-1] = 1
    return (np.fft.irfft(F * ph, n, axis=0) * e).reshape(r.shape)


def timings(person, words, rec):
    """word number -> its recording's timing and rest gravity, sessions 1-6"""
    tri = pd.read_csv(TRIALS)
    tri = tri[(tri.kind == "word") & (tri.subject == person)].drop_duplicates(["session", "number"]).set_index(["session", "number"])
    out = {}
    for i, w in enumerate(words):
        t, x = tri.loc[(w["session"], w["number"])], rec[person, w["session"], w["number"]]
        assert t.content == w["word"] and t.synth_rate == 1.0
        out[i] = dict(n=len(x), m0=int(round(t.meas_start_s * FS)), m1=int(round(t.meas_end_s * FS)), scale=t.fit_scale,
                      shift=t.fit_shift_s, gravity=C.gravity_dirs(x))
    return out


def recorded(split, share):
    return split["train"] if share == 100 else split["real"][str(share)]


def calibrate(person, test, share, eng, words, rec, tms, split):
    """the person's fit on the recorded words -> (recorded words, basis, coefficients, ridges, the generator after it)"""
    real = [i for i in recorded(split, share) if (person, words[i]["session"], words[i]["number"]) not in BROKEN]
    spec = SB.make_basis(np.concatenate([eng.spoken(words[i]["word"]) for i in split["train"]]), np.linspace(0.05, 0.95, 7))
    rng = np.random.default_rng([test, share, PEOPLE.index(person)])
    coef, ridge = fit(eng, spec, trials(person, [int(i) for i in rng.permutation(real)], words, rec, tms))
    return real, spec, coef, ridge, rng


def trials(person, ids, words, rec, tms):
    return [(words[i]["word"], tms[i], rec[person, words[i]["session"], words[i]["number"]].astype(float)) for i in ids]


def lenders(real, n, rng):
    """n recorded words to borrow timing from, each equally often"""
    return np.concatenate([rng.permutation(real) for _ in range(n // len(real) + 1)])[:n]


def new(person, test, share, eng, words, rec, tms, split):
    """the test session's words, synthetic"""
    real, spec, coef, _, _ = calibrate(person, test, share, eng, words, rec, tms, split)
    ids = [i for i, w in enumerate(words) if w["session"] == test]
    assert not set(ids) & set(split["train"])
    lend = lenders(real, len(ids), np.random.default_rng([test, share, PEOPLE.index(person), 1]))
    clean = [prepare(predict(eng, spec, coef, words[i]["word"], tms[int(j)])) for i, j in zip(ids, lend)]
    os.makedirs(f"{OUT}/signals", exist_ok=True)
    np.savez_compressed(f"{OUT}/signals/{person}_s{test}_a{share}_new.npz", words=np.array(ids), donor=lend, clean=np.array(clean))
    print(f"{person} s{test} a{share}: {len(ids)} new words", flush=True)


def one(person, test, share, eng, words, rec, tms, split):
    real, spec, coef, ridge, rng = calibrate(person, test, share, eng, words, rec, tms, split)
    gone = split["train"] if share == 100 else sorted(set(split["train"]) - set(recorded(split, share)))
    get = lambda i: rec[person, words[i]["session"], words[i]["number"]].astype(float)
    lend = lenders(real, len(gone), rng)
    while (lend == np.array(gone)).any():                   # only at a = 100: a word's own recording lends to others
        lend = lenders(real, len(gone), rng)
    left = {}
    clean, noisy = [], []
    for i, j in zip(gone, lend):
        j = int(j)
        if j not in left:
            left[j] = get(j) - predict(eng, spec, coef, words[j]["word"], tms[j])
        x = predict(eng, spec, coef, words[i]["word"], tms[j])
        clean.append(prepare(x))
        noisy.append(prepare(x + scramble(left[j], rng)))
    os.makedirs(f"{OUT}/signals", exist_ok=True)
    np.savez_compressed(f"{OUT}/signals/{person}_s{test}_a{share}.npz", words=np.array(gone), donor=lend,
                        clean=np.array(clean), noisy=np.array(noisy))

    row = dict(person=person, test=test, share=share, fitted_on=len(real), synthetic=len(gone), ridge=float(np.median(ridge)))
    held = trials(person, [i for i, w in enumerate(words) if w["session"] == test], words, rec, tms)
    for lo, hi in BANDS:
        T = sums(eng, spec, held, (lo, hi))
        row[f"r2_{lo:g}-{hi:g}"] = float(np.mean([1 - sse(T, s, coef[s]) / T["yy"][s] for s in range(5)]))
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tests", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    p.add_argument("--shares", type=int, nargs="+", default=SHARES)
    p.add_argument("--people", nargs="+", default=PEOPLE)
    p.add_argument("--new", action="store_true", help="the test session's words, for train.py's synth_new")
    a = p.parse_args()
    with open(SPLITS, encoding="utf-8") as f:
        splits = json.load(f)
    words, eng, rec = load_words(), Engine(), recordings(SPIKE_SAFE)
    path = f"{OUT}/calibration_{'-'.join(a.people)}.csv" if a.people != PEOPLE else f"{OUT}/calibration.csv"
    old = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            old = list(csv.DictReader(f))
    for person in a.people:
        tms = timings(person, words, rec)
        for test in a.tests:
            for share in a.shares:
                if a.new:
                    new(person, test, share, eng, words, rec, tms, splits[str(test)])
                    continue
                row = one(person, test, share, eng, words, rec, tms, splits[str(test)])
                old = [r for r in old if (r["person"], int(r["test"]), int(r["share"])) != (person, test, share)] + [row]
                pd.DataFrame(old).to_csv(path, index=False)
                print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)


if __name__ == "__main__":
    main()
