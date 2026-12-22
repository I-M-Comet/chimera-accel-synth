"""
Measured vs synthetic skin accelerometers: the 5-sensor recordings (data/hybrid_accel_5ch_emg_6ch)
against CHIMERA's virtual sensors (accel/src, written per item by accel/tools/synth-batch.ts).

    python accel/tools/compare.py --data <recordings> --synth <synth-batch out> --out <dir> [options]

The recordings: <data>/{word,sentence}/<subject>/IMU/session_<n>/word<k>[_1].mat, `save_data`
int16 [5 sensors, 6 channels, samples]; channels 0-2 are the accelerometer's x, y, z at 16384
counts per g (the rest reads 0.97-1.0 g). Labels: <data>/word/Word_List_session_<n>.csv and
<data>/sentence/Sentence_List_session_1.csv (Number, Content). session_0 (practice) is left out.

Per trial:
 1. the speech span in each: the RMS envelope of all 15 band-passed channels, a threshold at
    floor + frac * (peak - floor), runs shorter than 50 ms dropped, gaps shorter than --gap closed,
    the run with the most energy kept. The synthetic span (in its readings at its own rate) runs
    from the first run above its threshold to the last (extent): it has no stray movement, and
    said slowly it holds each sound still between fast movements.
    Sentences were said a word at a time (1.5-2.5 s pauses): a sentence trial gets one burst per word
    (word_bursts: the lowest threshold that gives as many bursts as words), and each burst is matched
    to its word's own synthetic (the word lists' items, synthesized alone); steps 2 and 5 run per word,
    and the trial's synthetic is the words' readings, each in its stretch of the trial.
 2. speaking rate: given several --synth folders (the same items said at other engine rates,
    synth-batch --rate), each span or burst first takes the rate whose synthetic span is nearest its
    length. The engine's slower rate lengthens the segments but keeps the movements between them as
    fast, which a linear stretch does not. Then the synthetic sensors' paths (synth-batch's
    .kin.f32: positions, turns, twists and rolls) are re-timed linearly so their span lands on the measured one,
    and only then differentiated (a cubic spline's second derivative): a movement made k times
    slower has 1/k^2 the acceleration, and its tilt (gravity's share on each axis) changes as much
    as before, only slower. Stretching the readings themselves would keep the fast movement's
    acceleration. With one folder, the linear re-timing does it all.
 3. gravity alignment (default; --no-align to skip): per sensor, the smallest rotation taking the
    synthetic sensor's rest gravity direction onto the trial's measured median direction. How a
    board sits differs by person and session; this corrects its tilt (2 of the 3 rotations).
 4. both band-passed (zero phase, default 0.3-20 Hz: gravity and drift out, the same filter for both).
 5. a fitted re-timing (default; --no-fit to skip): the span-on-span timing scaled by up to
    --fit-scale either way and shifted by up to --fit-shift s, one for all 15 axes, the grid point
    with the best mean r kept (--fit-scale-steps scales evenly in log, --fit-steps shifts; 5 x 5).
    A wider scale range raises r but the null's more (docs/accel.md 12.1, --frac): it fits chance.
    The thresholds' ends are rough (a mouth set before the word, a slow
    close); this finds the linear timing that fits best, and the null pairs get the same search.
 6. over the span +- --pad (a sentence: each burst +- pad): Pearson r per sensor axis (at zero lag,
    and the best within +- --max-lag), r of each sensor's vector magnitude (whatever the axes), RMS of
    both, and a null r: another item's synthetic signal through the same steps (what r comes to by
    chance for two utterances; for a sentence, other sentences' words, one per burst).

Writes <out>/trials.csv (one row per trial, sensor and axis; axis "mag" for the magnitude),
<out>/summary.csv, <out>/gravity.csv, <out>/summary_<kind>.png and example plots in <out>/plots/.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfiltfilt

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LSB_PER_G = 16384.0
G = 9.80665
SENSORS = ["S1", "S2", "S3", "S4", "S5"]
AXES = ["x", "y", "z"]
COLORS = ["#d62728", "#ff7f0e", "#9467bd", "#2ca02c", "#1f77b4"]


# ---------------------------------------------------------------- loading

def labels(data: str, kind: str) -> dict[int, dict[int, str]]:
    """session -> number -> content"""
    def read(p):
        df = pd.read_csv(p, encoding="utf-8-sig")
        return {int(n): str(c).strip() for n, c in zip(df["Number"], df["Content"])}

    if kind == "word":
        out = {}
        for s in range(1, 100):
            p = os.path.join(data, "word", f"Word_List_session_{s}.csv")
            if not os.path.exists(p):
                break
            out[s] = read(p)
        return out
    return {1: read(os.path.join(data, "sentence", "Sentence_List_session_1.csv"))}


def trials(data: str, kinds: list[str], subjects: list[str] | None, sessions: list[int] | None):
    for kind in kinds:
        lab = labels(data, kind)
        root = os.path.join(data, kind)
        subs = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d, "IMU")))
        for subj in subs:
            if subjects and subj not in subjects:
                continue
            for sess, names in lab.items():
                if sessions and sess not in sessions:
                    continue
                d = os.path.join(root, subj, "IMU", f"session_{sess}")
                if not os.path.isdir(d):
                    continue
                found = []
                for f in os.listdir(d):
                    m = re.fullmatch(r"word(\d+)(?:_\d+)?\.mat", f)
                    if m and int(m.group(1)) in names:
                        found.append((int(m.group(1)), f))
                for n, f in sorted(found):
                    yield dict(subject=subj, kind=kind, session=sess, number=n, content=names[n], path=os.path.join(d, f))


def load_measured(path: str) -> np.ndarray:
    """[T, 5, 3] in g"""
    d = sio.loadmat(path)["save_data"]
    return np.transpose(d[:, :3, :].astype(float) / LSB_PER_G, (2, 0, 1))


class Synth:
    """synth-batch.ts's output: each item's sensor paths, read out as accelerometers at any timing"""

    def __init__(self, folder: str, fs: float):
        with open(os.path.join(folder, "index.json"), encoding="utf-8") as f:
            self.index = json.load(f)
        sites = {x["id"]: x for x in self.index["settings"]["sites"]}
        # [5 sensors, 3 axes (X, Y, Z), 3 head-frame components]
        self.axes0 = np.array([[sites[sid]["axisX"], sites[sid]["axisY"], sites[sid]["axisZ"]] for sid in SENSORS], float)
        self.rate = float(self.index["settings"].get("rate", 1.0))
        self.folder, self.fs, self.cache, self.rolls = folder, fs, {}, {}

    def __contains__(self, content: str) -> bool:
        it = self.index["items"].get(content)
        return bool(it and it.get("kinFile") and os.path.exists(os.path.join(self.folder, it["kinFile"])))

    def transcription(self, content: str) -> str:
        return self.index["items"][content]["transcription"]

    def paths(self, content: str):
        """(duration s, position spline [m], turn spline [rad], twist spline [rad]) of S1-S5, the
        clock from the item's start. Older outputs have 4 values per site (no twist): read as 0.
        The roll (about the head's forward axis; 6 values per site) is `roll(content)`."""
        if content not in self.cache:
            it = self.index["items"][content]
            nf = int(self.index["settings"].get("kinFields", 4))
            k = np.fromfile(os.path.join(self.folder, it["kinFile"]), dtype="<f4").astype(float)
            k = k.reshape(it["kinFrames"], -1, nf)[:, :5]
            t = np.arange(len(k)) / it["kinFs"]
            tw = k[:, :, 4] if nf > 4 else np.zeros_like(k[:, :, 3])
            ro = k[:, :, 5] if nf > 5 else np.zeros_like(k[:, :, 3])
            self.cache[content] = (t[-1], CubicSpline(t, k[:, :, :3].reshape(len(k), -1), axis=0),
                                   CubicSpline(t, k[:, :, 3], axis=0), CubicSpline(t, tw, axis=0))
            self.rolls[content] = CubicSpline(t, ro, axis=0)
        return self.cache[content]

    def roll(self, content: str):
        """roll spline [rad]: S1-S5's turn about the head's forward axis x (0 in older outputs)"""
        self.paths(content)
        return self.rolls[content]

    def readings(self, content: str, tau: np.ndarray, rate: float = 1.0) -> np.ndarray:
        """[len(tau), 5, 3] in g: the sensors at item times tau, the item played `rate` times slower
        (tau advancing 1/rate s per s), so accelerations are the paths' second derivative / rate^2"""
        T, pos, turn, twist = self.paths(content)
        inside = (tau >= 0) & (tau <= T)
        tc = np.clip(tau, 0, T)
        a = pos(tc, 2).reshape(len(tau), 5, 3) / rate ** 2
        a[~inside] = 0.0
        ang, ro = turn(tc), self.roll(content)(tc)
        w = a.copy()
        w[..., 1] += G
        # the axes turned by ang about z, then by ro about x: f_j = (Rx(ro) Rz(ang) e_j) . w = e_j . (Rz(-ang) Rx(-ro) w)
        c, s = np.cos(ro), np.sin(ro)
        w = np.stack([w[..., 0], w[..., 1] * c + w[..., 2] * s, -w[..., 1] * s + w[..., 2] * c], axis=-1)
        c, s = np.cos(ang), np.sin(ang)
        wr = np.stack([w[..., 0] * c + w[..., 1] * s, -w[..., 0] * s + w[..., 1] * c, w[..., 2]], axis=-1)
        f = np.einsum("sjc,tsc->tsj", self.axes0, wr) / G
        # each twisted first by psi about its own X (Y' = cY + sZ, Z' = cZ - sY)
        psi = twist(tc)
        cp, sp = np.cos(psi), np.sin(psi)
        return np.stack([f[..., 0], cp * f[..., 1] + sp * f[..., 2], cp * f[..., 2] - sp * f[..., 1]], axis=-1)

    def natural(self, content: str) -> np.ndarray:
        """the readings at the item's own timing, at fs"""
        T = self.paths(content)[0]
        return self.readings(content, np.arange(int(T * self.fs) + 1) / self.fs)


class Rates:
    """One or more synth-batch outputs of the same items, each said at its own speaking rate (the
    engine's `rate`: segments last 1/rate as long, the movements between them keep their speed). A
    measured span or burst takes the rate whose synthetic span is nearest its length (by ratio); the
    linear re-timing then only covers what is left. With one folder: that folder, as before."""

    def __init__(self, folders: list[str], fs: float, band: tuple[float, float], frac: float, gap: float):
        self.syns = sorted((Synth(d, fs) for d in folders), key=lambda s: -s.rate)
        self.fs, self.band, self.frac, self.gap = fs, band, frac, gap
        self.spans: dict[tuple[int, str], tuple[np.ndarray, int, int]] = {}

    def __contains__(self, content: str) -> bool:
        return all(content in s for s in self.syns)

    def transcription(self, content: str) -> str:
        return self.syns[0].transcription(content)

    def natural(self, i: int, content: str):
        """(readings at the item's own timing, span start, span end) for rate number i"""
        key = (i, content)
        if key not in self.spans:
            nat = self.syns[i].natural(content)
            s0, s1 = extent(envelope(bandpass(nat, self.fs, *self.band), self.fs), self.fs, self.frac)
            self.spans[key] = (nat, s0, s1)
        return self.spans[key]

    def pick(self, content: str, length: int):
        """(Synth, natural readings, span start, span end) at the rate whose span is nearest `length` samples"""
        def miss(i):
            _, s0, s1 = self.natural(i, content)
            return abs(np.log(max(1, length) / max(1, s1 - s0)))
        i = min(range(len(self.syns)), key=miss)
        return (self.syns[i], *self.natural(i, content))


# ---------------------------------------------------------------- signal steps

def rot_between(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """the smallest rotation taking direction u onto direction v"""
    u = u / np.linalg.norm(u)
    v = v / np.linalg.norm(v)
    w = np.cross(u, v)
    s, c = np.linalg.norm(w), float(np.dot(u, v))
    if s < 1e-9:
        if c > 0:
            return np.eye(3)
        p = np.cross(u, [1, 0, 0] if abs(u[0]) < 0.9 else [0, 1, 0])
        p /= np.linalg.norm(p)
        return 2 * np.outer(p, p) - np.eye(3)
    k = w / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    a = np.arctan2(s, c)
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def gravity_dirs(x: np.ndarray) -> np.ndarray:
    """[5, 3] unit vectors: each sensor's median reading"""
    g = np.median(x, axis=0)
    return g / np.linalg.norm(g, axis=1, keepdims=True)


def bandpass(x: np.ndarray, fs: float, lo: float, hi: float) -> np.ndarray:
    """zero-phase Butterworth band-pass along time, each end held at its value for 2 s first"""
    sos = butter(2, [lo, min(hi, 0.45 * fs)], btype="band", fs=fs, output="sos")
    n = int(2 * fs)
    flat = x.reshape(len(x), -1)
    padded = np.concatenate([np.repeat(flat[:1], n, 0), flat, np.repeat(flat[-1:], n, 0)])
    y = sosfiltfilt(sos, padded, axis=0)[n:-n]
    return y.reshape(x.shape)


def envelope(bp: np.ndarray, fs: float, win: float = 0.1) -> np.ndarray:
    e2 = (bp.reshape(len(bp), -1) ** 2).mean(axis=1)
    k = max(1, int(round(win * fs)))
    return np.sqrt(np.convolve(e2, np.ones(k) / k, mode="same"))


def _runs(on: np.ndarray) -> list[list[int]]:
    """[start, end) of each run of True"""
    d = np.diff(np.concatenate([[0], on.astype(np.int8), [0]]))
    return [[int(s), int(e)] for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]


def _floored(env: np.ndarray, fs: float, edge: float):
    """the envelope with its first and last `edge` s set to the floor (the filters' ends), and the floor
    (the 10th percentile: the quiet share of the trial)"""
    e = env.copy()
    m = int(edge * fs)
    floor = float(np.percentile(e[m:len(e) - m] if len(e) > 2 * m + 4 else e, 10))
    if m:
        e[:m] = floor
        e[-m:] = floor
    return e, floor


def _closed(runs: list[list[int]], gap: float) -> list[list[int]]:
    """runs with the gaps shorter than `gap` samples closed"""
    out: list[list[int]] = []
    for r in runs:
        if out and r[0] - out[-1][1] < gap:
            out[-1][1] = r[1]
        else:
            out.append(list(r))
    return out


def span(env: np.ndarray, fs: float, frac: float, gap: float, edge: float = 0.1):
    """(start, end) in samples of the most energetic active run, the threshold and the floor"""
    e, floor = _floored(env, fs, edge)
    thr = floor + frac * (float(e.max()) - floor)
    runs = _runs(e > thr)
    runs = _closed([r for r in runs if r[1] - r[0] >= 0.05 * fs] or runs, gap * fs)
    if not runs:
        return 0, len(e), thr, floor
    best = max(runs, key=lambda r: float((e[r[0]:r[1]] ** 2).sum()))
    return best[0], best[1], thr, floor


def extent(env: np.ndarray, fs: float, frac: float, edge: float = 0.1):
    """(start, end) in samples from the first to the last run above the threshold (runs of 50 ms or
    more): the synthetic's span. It has no noise or stray movement, and said slowly it holds each
    sound still between fast movements, so its most energetic run alone would be one movement."""
    e, floor = _floored(env, fs, edge)
    thr = floor + frac * (float(e.max()) - floor)
    runs = [r for r in _runs(e > thr) if r[1] - r[0] >= 0.05 * fs] or _runs(e > thr)
    if not runs:
        return 0, len(e)
    return runs[0][0], runs[-1][1]


def word_bursts(env: np.ndarray, fs: float, n: int, gap: float = 0.3, join: float = 0.8, edge: float = 0.1):
    """A sentence said a word at a time (the recordings pause 1.5-2.5 s between words): n (start, end)
    sample pairs, one per word, the threshold, the floor and whether n came out without splitting.
    The lowest threshold, floor + frac * (peak - floor) for frac 0.1 to 0.6, at which the active runs
    (80 ms or longer, gaps under `gap` s closed, those with under 5% of the strongest one's energy
    dropped) come to n once the extra ones are dealt with: two runs closer than `join` s are one word
    (closest first), otherwise the weakest run goes. Too few at every threshold: the longest burst is
    split at its quietest point (its outer fifths excluded) until there are n."""
    e, floor = _floored(env, fs, edge)
    peak = float(e.max())

    def energy(r):
        return float((e[r[0]:r[1]] ** 2).sum())

    most = None
    for frac in np.arange(0.1, 0.6001, 0.025):
        thr = floor + frac * (peak - floor)
        runs = _closed([r for r in _runs(e > thr) if r[1] - r[0] >= 0.08 * fs], gap * fs)
        if runs:
            top = max(energy(r) for r in runs)
            runs = [r for r in runs if energy(r) >= 0.05 * top]
        while len(runs) > n:
            gaps = [runs[i + 1][0] - runs[i][1] for i in range(len(runs) - 1)]
            i = int(np.argmin(gaps)) if gaps else 0
            if gaps and gaps[i] < join * fs:
                runs[i:i + 2] = [[runs[i][0], runs[i + 1][1]]]
            else:
                runs.pop(int(np.argmin([energy(r) for r in runs])))
        if len(runs) == n:
            return runs, thr, floor, True
        if most is None or len(runs) > len(most[0]):
            most = (runs, thr)
    runs, thr = most
    runs = runs or [[0, len(e)]]
    while len(runs) < n:
        i = int(np.argmax([r[1] - r[0] for r in runs]))
        a, b = runs[i]
        q = (b - a) // 5
        if b - a < 4:
            break
        cut = a + q + int(np.argmin(e[a + q:b - q]))
        runs[i:i + 1] = [[a, cut], [cut, b]]
    return runs, thr, floor, False


def sentence_words(content: str) -> list[str]:
    """a sentence's words as synth-batch.ts keyed them (each also a word list's item, lower case)"""
    return re.findall(r"[a-z']+", content.lower())


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


def lagged(meas: np.ndarray, syn: np.ndarray, idx: np.ndarray, k: int):
    """r over the samples idx at zero lag, the best r within +-k samples and its lag (synthetic later: positive)"""
    r0 = pearson(meas[idx], syn[idx])
    best, lag = r0, 0
    for L in range(-k, k + 1):
        if L == 0 or idx[0] + L < 0 or idx[-1] + L >= len(meas):
            continue
        r = pearson(meas[idx + L], syn[idx])
        if r > best:
            best, lag = r, L
    return r0, best, lag


# ---------------------------------------------------------------- one trial

def analyse(tr: dict, meas_raw: np.ndarray, syn: Rates, items: list[str], nulls: list[str] | None, a) -> dict:
    """One trial against the synthetic. A word trial: its one speech span matched to the word's synthetic.
    A sentence trial (said a word at a time): its words' bursts, each matched to that word's synthetic
    (synthesized alone), each re-timed onto its own burst; the trial's synthetic is the words' readings,
    each in its own stretch of the trial (the stretches meet halfway between bursts).
    nulls: the same number of other items, put through the same steps."""
    fs = a.fs
    n = len(meas_raw)
    band = (a.band[0], a.band[1])
    gm = gravity_dirs(meas_raw)
    mbp = bandpass(meas_raw, fs, *band)
    menv = envelope(mbp, fs)
    if tr["kind"] == "word":
        m0, m1, mthr, _ = span(menv, fs, a.frac, a.gap)
        segs, exact = [[m0, m1]], True
    else:
        segs, mthr, _, exact = word_bursts(menv, fs, len(items), a.gap)
    bounds = [0] + [(segs[i][1] + segs[i + 1][0]) // 2 for i in range(len(segs) - 1)] + [n]
    pad = int(round(a.pad * fs))
    mask = np.zeros(n, bool)
    for b0, b1 in segs:
        mask[max(0, b0 - pad):min(n, b1 + pad)] = True
    idx = np.flatnonzero(mask)
    t = np.arange(n) / fs

    def piece(item: str, b0: int, b1: int, align: bool):
        """one item's readings over the trial's clock as a function of its re-timing: said at the rate
        nearest the burst's length, then span on span onto the burst (b0, b1) at scale 1, shift 0;
        `scale` times slower again about the burst's middle, `shift` s later; gravity-aligned (not
        band-passed)"""
        one, nat, s0, s1 = syn.pick(item, b1 - b0)
        k0 = (b1 - b0) / max(1, s1 - s0)
        cs, cb = (s0 + s1) / 2 / fs, (b0 + b1) / 2 / fs
        g = gravity_dirs(nat)
        R = np.array([rot_between(g[i], gm[i]) for i in range(5)]) if align else None

        def at(scale: float = 1.0, shift: float = 0.0) -> np.ndarray:
            k = k0 * scale
            x = one.readings(item, cs + (t - cb - shift) / k, k)
            return x if R is None else np.einsum("tsc,sdc->tsd", x, R)

        return dict(at=at, s=(s0, s1), k=k0, g=g, rate=one.rate)

    def fit_one(at, b0: int, b1: int):
        """the re-timing (one for all 15 axes) within the grid that correlates best on average over the burst +- pad"""
        if a.no_fit:
            return 1.0, 0.0
        l0, l1 = max(0, b0 - pad), min(n, b1 + pad)
        best = (-2.0, 1.0, 0.0)
        for c in fit_scales(a):
            for d in np.linspace(-a.fit_shift, a.fit_shift, a.fit_steps):
                x = bandpass(at(c, d), fs, *band)
                r = float(np.nanmean([pearson(mbp[l0:l1, i, j], x[l0:l1, i, j]) for i in range(5) for j in range(3)]))
                if r > best[0]:
                    best = (r, c, d)
        return best[1], best[2]

    def compose(xs: list[np.ndarray]) -> np.ndarray:
        out = np.empty((n, 5, 3))
        for i, x in enumerate(xs):
            out[bounds[i]:bounds[i + 1]] = x[bounds[i]:bounds[i + 1]]
        return bandpass(out, fs, *band)

    def run(names: list[str], align: bool, fit: bool):
        """(span on span, fitted, the pieces, the fits), band-passed"""
        ps = [piece(it, b0, b1, align) for it, (b0, b1) in zip(names, segs)]
        sos = compose([p["at"]() for p in ps])
        if not fit:
            return sos, None, ps, None
        fits = [fit_one(p["at"], b0, b1) for p, (b0, b1) in zip(ps, segs)]
        return sos, compose([p["at"](c, d) for p, (c, d) in zip(ps, fits)]), ps, fits

    align = not a.no_align
    sbp, fbp, ps, fits = run(items, align, True)
    raw_bp = run(items, False, False)[0] if align else sbp
    nbp = nfbp = None
    if nulls:
        nbp, nfbp, _, _ = run(nulls, align, True)
    gs = ps[0]["g"]
    angle = np.degrees(np.arccos(np.clip((gm * gs).sum(axis=1), -1, 1)))

    lag = int(round(a.max_lag * fs))
    rows = []
    base = dict(subject=tr["subject"], kind=tr["kind"], session=tr["session"], number=tr["number"], content=tr["content"],
                words=len(items), bursts_exact=exact,
                meas_start_s=segs[0][0] / fs, meas_end_s=segs[-1][1] / fs,
                meas_speech_s=sum(b1 - b0 for b0, b1 in segs) / fs,
                synth_speech_s=sum(p["s"][1] - p["s"][0] for p in ps) / fs,
                speed_ratio=float(np.median([p["k"] for p in ps])),
                synth_rate=float(np.median([p["rate"] for p in ps])),
                fit_scale=float(np.median([c for c, _ in fits])), fit_shift_s=float(np.median([d for _, d in fits])))
    for s in range(5):
        for ai, ax in enumerate(AXES + ["mag"]):
            pick = (lambda x: np.linalg.norm(x[:, s], axis=1)) if ax == "mag" else (lambda x: x[:, s, ai])
            mm, ss, rr, ff = pick(mbp), pick(sbp), pick(raw_bp), pick(fbp)
            r0, rb, lg = lagged(mm, ss, idx, lag)
            rows.append(dict(base, sensor=SENSORS[s], axis=ax, r=r0, r_best=rb, lag_s=lg / fs,
                             r_fit=pearson(mm[idx], ff[idx]),
                             r_null=pearson(mm[idx], pick(nbp)[idx]) if nbp is not None else np.nan,
                             r_null_fit=pearson(mm[idx], pick(nfbp)[idx]) if nfbp is not None else np.nan,
                             r_noalign=pearson(mm[idx], rr[idx]),
                             rms_meas_g=float(np.std(mm[idx])), rms_synth_g=float(np.std(ss[idx])),
                             gravity_angle_deg=float(angle[s]),
                             meas_gx=float(gm[s, 0]), meas_gy=float(gm[s, 1]), meas_gz=float(gm[s, 2]),
                             synth_gx=float(gs[s, 0]), synth_gy=float(gs[s, 1]), synth_gz=float(gs[s, 2])))
    return dict(rows=rows, mbp=mbp, sbp=sbp, fbp=fbp, menv=menv, mthr=mthr, bursts=segs, mask=mask, items=items)


def fit_scales(a) -> np.ndarray:
    """the fitted re-timing's scales: --fit-scale-steps points, evenly spaced in log, from 1/--fit-scale to --fit-scale"""
    return np.geomspace(1 / a.fit_scale, a.fit_scale, getattr(a, "fit_scale_steps", None) or a.fit_steps)


def repeat_pair(A: np.ndarray, B: np.ndarray, kind: str, a) -> dict:
    """two measured trials (same person): B re-timed span on span onto A (and fitted, as the synthetic),
    gravity-aligned, band-passed; r per sensor axis over A's span +- pad"""
    fs = a.fs
    gap = a.gap
    abp = bandpass(A, fs, a.band[0], a.band[1])
    m0, m1, _, _ = span(envelope(abp, fs), fs, a.frac, gap)
    b0, b1, _, _ = span(envelope(bandpass(B, fs, a.band[0], a.band[1]), fs), fs, a.frac, gap)
    k0 = (m1 - m0) / max(1, b1 - b0)
    cm, cb = (m0 + m1) / 2 / fs, (b0 + b1) / 2 / fs
    ga, gb = gravity_dirs(A), gravity_dirs(B)
    R = [rot_between(gb[i], ga[i]) for i in range(5)]
    tb = np.arange(len(B)) / fs
    t = np.arange(len(A)) / fs
    flat = B.reshape(len(B), -1)
    pad = int(round(a.pad * fs))
    w0, w1 = max(0, m0 - pad), min(len(A), m1 + pad)

    def at(scale=1.0, shift=0.0):
        tau = cb + (t - cm - shift) / (k0 * scale)
        x = np.stack([np.interp(tau, tb, flat[:, c]) for c in range(flat.shape[1])], axis=1).reshape(len(A), 5, 3)
        if not a.no_align:
            x = np.stack([x[:, i] @ R[i].T for i in range(5)], axis=1)
        return bandpass(x, fs, a.band[0], a.band[1])

    def rs(x):
        return np.array([[pearson(abp[w0:w1, i, j], x[w0:w1, i, j]) for j in range(3)] for i in range(5)])

    r_span = rs(at())
    best = (-2.0, r_span)
    if not a.no_fit:
        for c in fit_scales(a):
            for d in np.linspace(-a.fit_shift, a.fit_shift, a.fit_steps):
                r = rs(at(c, d))
                if np.nanmean(r) > best[0]:
                    best = (float(np.nanmean(r)), r)
    return dict(span=r_span, fit=best[1])


def repeats(a, trs: list, rng) -> pd.DataFrame:
    """The recordings against themselves: each word a person said in two sessions with the same list
    (1 and 7), and, as the null, against another word of theirs from the other session."""
    rows = []
    by = {}
    for tr in trs:
        if tr["kind"] == "word":
            by.setdefault((tr["subject"], tr["session"]), {})[tr["content"]] = tr["path"]
    for subj in sorted({k[0] for k in by}):
        sessions = sorted(s for (sj, s) in by if sj == subj)
        pairs = [(s1, s2) for i, s1 in enumerate(sessions) for s2 in sessions[i + 1:] if set(by[(subj, s1)]) == set(by[(subj, s2)])]
        for s1, s2 in pairs:
            first, second = by[(subj, s1)], by[(subj, s2)]
            words = sorted(first)
            for w in words:
                A = load_measured(first[w])
                others = [x for x in words if x != w]
                other = others[rng.integers(len(others))]
                same = repeat_pair(A, load_measured(second[w]), "word", a)
                diff = repeat_pair(A, load_measured(second[other]), "word", a)
                for i in range(5):
                    for j in range(3):
                        rows.append(dict(subject=subj, sessions=f"{s1}-{s2}", content=w, sensor=SENSORS[i], axis=AXES[j],
                                         r=same["span"][i, j], r_fit=same["fit"][i, j],
                                         r_null=diff["span"][i, j], r_null_fit=diff["fit"][i, j]))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- plots

def plot_trial(tr: dict, res: dict, transcription: str, fs: float, path: str) -> None:
    rows = pd.DataFrame(res["rows"])
    mbp, sbp = res["mbp"], res["fbp"]
    t = np.arange(len(mbp)) / fs
    bursts, items = res["bursts"], res["items"]
    shade = _runs(res["mask"])
    lo, hi = max(0, shade[0][0] / fs - 0.4), min(t[-1], shade[-1][1] / fs + 0.4)
    sentence = len(bursts) > 1
    fig = plt.figure(figsize=(24 if sentence else 16, 13))
    gs = fig.add_gridspec(6, 4, height_ratios=[0.8] + [1] * 5, hspace=0.45, wspace=0.18)
    ax = fig.add_subplot(gs[0, :])
    senv = envelope(sbp, fs)
    ax.plot(t, res["menv"], color="k", lw=1, label="measured envelope")
    ax.plot(t, senv, color="tab:orange", lw=1, label="synthetic envelope (re-timed)")
    ax.axhline(res["mthr"], color="gray", ls="--", lw=0.8, label="threshold")
    for i, (b0, b1) in enumerate(bursts):
        ax.axvspan(b0 / fs, b1 / fs, color="tab:blue", alpha=0.12, label="speech span" if i == 0 else None)
        if sentence:
            ax.text((b0 + b1) / 2 / fs, 0.97, items[i], transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9)
    ax.set_xlim(lo, hi)
    ax.set_ylabel("RMS (g)")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), fontsize=8, ncol=4, frameon=False)
    sr = rows.iloc[0]
    what = (f"{len(bursts)} words' bursts{'' if sr.bursts_exact else ' (some split: fewer found)'}: measured {sr.meas_speech_s:.2f} s in all, "
            f"synthetic {sr.synth_speech_s:.2f} s (each re-timed onto its burst, median x{sr.speed_ratio:.2f}, "
            f"then fitted, median x{sr.fit_scale:.2f}, {sr.fit_shift_s * 1000:+.0f} ms)") if sentence else (
            f"speech span: measured {sr.meas_speech_s:.2f} s, synthetic {sr.synth_speech_s:.2f} s "
            f"(re-timed x{sr.speed_ratio:.2f}, then fitted x{sr.fit_scale:.2f}, {sr.fit_shift_s * 1000:+.0f} ms)")
    ax.set_title(what, fontsize=9, loc="left")
    for s in range(5):
        for ai, name in enumerate(AXES + ["mag"]):
            a = fig.add_subplot(gs[s + 1, ai])
            if name == "mag":
                mm, ss = np.linalg.norm(mbp[:, s], axis=1), np.linalg.norm(sbp[:, s], axis=1)
            else:
                mm, ss = mbp[:, s, ai], sbp[:, s, ai]
            for w0, w1 in shade:
                a.axvspan(w0 / fs, w1 / fs, color="0.92", zorder=0)
            a.plot(t, mm * 1000, color="k", lw=0.9, label="measured")
            a.plot(t, ss * 1000, color=COLORS[s], lw=1.1, label="synthetic")
            a.set_xlim(lo, hi)
            r = rows[(rows.sensor == SENSORS[s]) & (rows.axis == name)].iloc[0]
            a.set_title(f"{SENSORS[s]} {name}   r span {r.r:+.2f}  fitted {r.r_fit:+.2f}  null {r.r_null_fit:+.2f}   "
                        f"rms {r.rms_meas_g * 1000:.0f}/{r.rms_synth_g * 1000:.0f} mg", fontsize=8)
            a.tick_params(labelsize=7)
            if ai == 0:
                a.set_ylabel("mg", fontsize=8)
            if s == 4:
                a.set_xlabel("time (s, measured clock)", fontsize=8)
            if s == 0 and ai == 0:
                a.legend(fontsize=7, loc="upper left")
    fig.suptitle(f"{tr['subject']}  {tr['kind']} session {tr['session']} #{tr['number']}: \"{tr['content']}\"   /{transcription}/\n"
                 f"black: measured, colour: synthetic (re-timed: span on span, then fitted; gravity-aligned); both band-passed; "
                 f"grey: what r is computed over{' (each word burst +- pad)' if sentence else ''}", fontsize=11)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=90, bbox_inches="tight")
    plt.close(fig)


def plot_summary(df: pd.DataFrame, kind: str, path: str) -> None:
    d = df[df.kind == kind]
    if d.empty:
        return
    cols = AXES + ["mag"]
    panels = [("r", "r, span on span"), ("r_null", "null r, span on span"), ("r_fit", "r, fitted timing"), ("r_null_fit", "null r, fitted timing")]
    fig, axs = plt.subplots(1, 6, figsize=(26, 4.2), gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 1.4, 1.4]))
    for a, (col, name) in zip(axs[:4], panels):
        m = d.groupby(["sensor", "axis"])[col].mean().unstack()[cols].reindex(SENSORS)
        im = a.imshow(m.values, vmin=-0.6, vmax=0.6, cmap="RdBu_r")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                a.text(j, i, f"{m.values[i, j]:+.2f}", ha="center", va="center", fontsize=9)
        a.set_xticks(range(len(cols)), cols)
        a.set_yticks(range(5), SENSORS)
        a.set_title(f"{kind}: mean {name}", fontsize=10)
    fig.colorbar(im, ax=axs[:4], shrink=0.8)
    per = d[d.axis != "mag"].groupby(["subject", "session", "number"])[["r", "r_null", "r_fit", "r_null_fit"]].mean()
    bins = np.linspace(-1, 1, 41)
    for a, (col, ncol, name) in zip(axs[4:], [("r", "r_null", "span on span"), ("r_fit", "r_null_fit", "fitted timing")]):
        a.hist(per[ncol], bins=bins, alpha=0.5, color="gray", label=f"null: another item (mean {per[ncol].mean():+.3f})")
        a.hist(per[col], bins=bins, alpha=0.6, color="tab:blue", label=f"matched (mean {per[col].mean():+.3f})")
        a.set_xlabel("trial's mean r over the 15 axes")
        a.set_ylabel("trials")
        a.legend(fontsize=8)
        a.set_title(f"{kind}, {name}: {len(per)} trials", fontsize=10)
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- main

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="the recordings' folder (word/, sentence/)")
    p.add_argument("--synth", required=True, nargs="+",
                   help="synth-batch.ts's output folder; several (the same items at other --rate) to pick, per measured span, the rate nearest its length")
    p.add_argument("--out", required=True)
    p.add_argument("--fs", type=float, default=111.0, help="the recordings' sampling rate (Hz)")
    p.add_argument("--kinds", nargs="+", default=["word", "sentence"], choices=["word", "sentence"])
    p.add_argument("--subjects", nargs="+")
    p.add_argument("--sessions", nargs="+", type=int)
    p.add_argument("--limit", type=int, help="at most this many trials per subject and kind")
    p.add_argument("--band", nargs=2, type=float, default=[0.3, 20.0], metavar=("LO", "HI"))
    p.add_argument("--frac", type=float, default=0.3, help="threshold between floor (0) and peak (1)")
    p.add_argument("--gap", type=float, default=0.3, help="close gaps shorter than this within a word (s)")
    p.add_argument("--pad", type=float, default=0.15, help="compare the span +- this (s)")
    p.add_argument("--max-lag", type=float, default=0.1, help="search lags within +- this (s)")
    p.add_argument("--no-align", action="store_true", help="no gravity alignment")
    p.add_argument("--no-fit", action="store_true", help="no fitted re-timing (span on span only)")
    p.add_argument("--fit-scale", type=float, default=1.25, help="fitted re-timing: up to this much slower or faster")
    p.add_argument("--fit-shift", type=float, default=0.2, help="fitted re-timing: up to this much earlier or later (s)")
    p.add_argument("--fit-steps", type=int, default=5, help="grid points of the fitted shift (and of the scale, unless --fit-scale-steps)")
    p.add_argument("--fit-scale-steps", type=int, help="grid points of the fitted scale (default --fit-steps)")
    p.add_argument("--no-repeats", action="store_true", help="skip the recordings-against-themselves reference")
    p.add_argument("--plots", type=int, default=2, help="example plots per subject and kind")
    p.add_argument("--plot", action="append", default=[], metavar="SUBJ/KIND/SESSION/NUMBER", help="also plot this trial")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    syn = Rates(a.synth, a.fs, (a.band[0], a.band[1]), a.frac, a.gap)
    print("speaking rates: " + ", ".join(f"{s.rate:g} ({os.path.basename(os.path.normpath(s.folder))})" for s in syn.syns), file=sys.stderr)
    want = {tuple(x.split("/")) for x in a.plot}
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    rows, missing, count = [], set(), {}
    # the items a trial is matched against: a word trial its word, a sentence trial its words (each
    # synthesized alone; the recordings say sentences a word at a time)
    def items_of(tr):
        return [tr["content"]] if tr["kind"] == "word" else sentence_words(tr["content"])

    pool: dict[str, list[str]] = {}
    all_trials = list(trials(a.data, a.kinds, a.subjects, a.sessions))
    for tr in all_trials:
        bag = pool.setdefault(tr["kind"], [])
        bag.extend(x for x in dict.fromkeys(items_of(tr)) if x in syn and x not in bag)
    for tr in all_trials:
        key = (tr["subject"], tr["kind"])
        if a.limit and count.get(key, 0) >= a.limit:
            continue
        items = items_of(tr)
        lacking = [x for x in items if x not in syn]
        if lacking or not items:
            missing.update(lacking or [tr["content"]])
            continue
        count[key] = count.get(key, 0) + 1
        meas = load_measured(tr["path"])
        # the null: as many other items (for a sentence, words of the other sentences), the same steps
        others = [c for c in pool[tr["kind"]] if c not in items]
        nulls = [others[i] for i in rng.integers(len(others), size=len(items))] if others else None
        res = analyse(tr, meas, syn, items, nulls, a)
        rows.extend(res["rows"])
        tag = (tr["subject"], tr["kind"], str(tr["session"]), str(tr["number"]))
        if count[key] <= a.plots or tag in want:
            plot_trial(tr, res, " | ".join(syn.transcription(x) for x in items), a.fs,
                       os.path.join(a.out, "plots", tr["kind"], f"{tr['subject']}_s{tr['session']}_{tr['number']:03d}.png"))
        if sum(count.values()) % 250 == 0:
            print(f"{sum(count.values())} trials…", file=sys.stderr)
    if missing:
        print(f"{len(missing)} items have no synthetic signal (run synth-batch.ts on their lists): {sorted(missing)[:8]}…", file=sys.stderr)
    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit("no trials compared")
    df.to_csv(os.path.join(a.out, "trials.csv"), index=False)

    df["rms_ratio"] = df.rms_synth_g / df.rms_meas_g
    summ = (df.groupby(["kind", "sensor", "axis"])
            .agg(trials=("r", "size"), r_mean=("r", "mean"), r_median=("r", "median"), r_best_mean=("r_best", "mean"), r_fit_mean=("r_fit", "mean"), r_null_fit_mean=("r_null_fit", "mean"),
                 lag_ms_median=("lag_s", lambda x: 1000 * x.median()), r_noalign_mean=("r_noalign", "mean"),
                 r_null_mean=("r_null", "mean"), rms_meas_mg=("rms_meas_g", lambda x: 1000 * x.median()),
                 rms_synth_mg=("rms_synth_g", lambda x: 1000 * x.median()), rms_ratio_median=("rms_ratio", "median"))
            .reset_index())
    summ.to_csv(os.path.join(a.out, "summary.csv"), index=False)
    grav = (df[df.axis == "x"].groupby(["kind", "subject", "sensor"])
            .agg(angle_deg=("gravity_angle_deg", "mean"), meas_gx=("meas_gx", "mean"), meas_gy=("meas_gy", "mean"), meas_gz=("meas_gz", "mean"),
                 synth_gx=("synth_gx", "mean"), synth_gy=("synth_gy", "mean"), synth_gz=("synth_gz", "mean"))
            .reset_index())
    grav.to_csv(os.path.join(a.out, "gravity.csv"), index=False)
    for kind in df.kind.unique():
        plot_summary(df, kind, os.path.join(a.out, f"summary_{kind}.png"))

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    for kind in df.kind.unique():
        d = df[df.kind == kind]
        n = d.groupby(["subject", "session", "number"]).ngroups
        sp = d.groupby(["subject", "session", "number"]).speed_ratio.first()
        print(f"\n== {kind}: {n} trials, speech span stretched x{sp.median():.2f} (median; IQR {sp.quantile(0.25):.2f}-{sp.quantile(0.75):.2f})")
        if len(syn.syns) > 1:
            rt = d.groupby(["subject", "session", "number"]).synth_rate.first()
            print("speaking rate picked (share of trials): "
                  + ", ".join(f"{k:g} {v:.0%}" for k, v in rt.value_counts(normalize=True).sort_index(ascending=False).items()))
        if kind == "sentence":
            ex = d.groupby(["subject", "session", "number"]).bursts_exact.first()
            print(f"word bursts: as many as words in {int(ex.sum())}/{len(ex)} trials (the rest: the longest split at its quietest point)")
        per = d[d.axis != "mag"].groupby(["subject", "session", "number"])[["r", "r_null", "r_fit", "r_null_fit"]].mean()
        print(f"trial's mean r over the 15 axes: span on span {per.r.mean():+.3f} (null {per.r_null.mean():+.3f}), "
              f"fitted timing {per.r_fit.mean():+.3f} (null {per.r_null_fit.mean():+.3f})")
        for col, name in [("r_mean", "mean r, span on span"), ("r_null_mean", "mean null r, span on span"),
                          ("r_fit_mean", "mean r, fitted timing"), ("r_null_fit_mean", "mean null r, fitted timing")]:
            t = summ[summ.kind == kind].pivot(index="sensor", columns="axis", values=col)[AXES + ["mag"]]
            print(f"{name}:\n" + t.round(3).to_string())
        t = summ[summ.kind == kind].pivot(index="sensor", columns="axis", values="rms_ratio_median")[AXES]
        print("RMS synthetic / measured (median):\n" + t.round(2).to_string())
        g = grav[grav.kind == kind].groupby("sensor").angle_deg.mean()
        print("rest gravity, model vs measured (deg, mean over subjects): " + ", ".join(f"{s} {v:.0f}" for s, v in g.items()))
    if "word" in a.kinds and not a.no_repeats:
        rp = repeats(a, all_trials, np.random.default_rng(a.seed + 1))
        if not rp.empty:
            rp.to_csv(os.path.join(a.out, "repeats.csv"), index=False)
            per = rp.groupby(["subject", "content"])[["r", "r_null", "r_fit", "r_null_fit"]].mean()
            print(f"\n== the recordings against themselves (same person, same word, two sessions with the same list): {len(per)} pairs")
            print(f"pair's mean r over the 15 axes: span on span {per.r.mean():+.3f} (null: another word {per.r_null.mean():+.3f}), "
                  f"fitted timing {per.r_fit.mean():+.3f} (null {per.r_null_fit.mean():+.3f})")
            t = rp.groupby(["sensor", "axis"]).r_fit.mean().unstack()[AXES]
            print("mean r, fitted timing:\n" + t.round(3).to_string())
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
