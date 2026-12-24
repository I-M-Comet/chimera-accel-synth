"""Shared by the decoder comparison (accel/decoder/README.md): where things are, the 600 words with their
labels, and the decoder's input format. Paths come from tools/gyrofit/paths.py (ACCEL_DATA, ACCEL_RESULTS);
everything here is written to <results>/decoder."""
import csv
import os
import sys

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "tools", "gyrofit")))
from paths import CACHE, DATA, RESULTS  # noqa: E402

OUT = os.environ.get("DECODER_OUT", f"{RESULTS}/decoder").replace("\\", "/")
SPLITS = f"{OUT}/splits.json"
PEOPLE = ["HHJ", "JJH", "LJSA", "LTG", "SMC"]
STEPS = 12000                         # updates of a full training run
SHARES = [25, 50, 75]                 # a: the percent of the training words that keep their recording
FULL = ["real100", "real100_synth"]   # the conditions with every recording: one run whatever a is
# the one broken recording: only its first 2.0 s are movement (the decoder project's preprocessing v2 cuts it alike)
BROKEN = {("LTG", 3, 96): 2.0}

# The labels' English column is CMUdict's 39 phones without stress. The viseme classes are the decoder
# project's 14 (its labels/600_word_TIMIT_mono.csv, reproduced for all 600 words): a diphthong and er are two.
PHONES = ("aa ae ah ao aw ay b ch d dh eh er ey f g hh ih iy jh k l m n ng ow oy p r s sh t th uh uw v w y z zh").split()
VISEME = dict(p=1, b=1, m=1, t=2, d=2, n=2, l=2, th=3, dh=3, s=4, z=4, sh=5, zh=5, ch=5, jh=5, f=6, v=6, k=7, g=7,
              ng=7, hh=7, r=8, w=9, iy=10, ih=10, y=10, eh=11, ae=11, aa=12, ah=12, ao=13, uh=14, uw=14)
TWO = dict(oy=("ao", "iy"), ow=("ao", "uw"), ay=("ah", "iy"), ey=("eh", "iy"), er=("ah", "r"), aw=("ah", "uw"))
N_CLASS = {"viseme": 14, "phoneme": 39}


def load_words():
    """the 600 words in order (session 1-6, 100 each): dict(word, session, number, viseme, phoneme), labels from 1"""
    out = []
    for s in range(1, 7):
        with open(f"{DATA}/word/Word_List_session_{s}.csv", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                ph = r["English"].split()
                out.append(dict(word=r["Content"].strip(), session=s, number=int(r["Number"]),
                                phoneme=[PHONES.index(p) + 1 for p in ph],
                                viseme=[VISEME[q] for p in ph for q in TWO.get(p, (p,))]))
    assert len(out) == 600 and all(w["number"] == i % 100 + 1 for i, w in enumerate(out))
    return out


def bandpass(x, band, order, fs=1000 / 9):
    """zero-phase Butterworth along time, each end held at its value for 2 s first (as tools/compare.py's, whose order
    is 2); band (low, high) in Hz, low 0: a low-pass"""
    lo, hi = band
    sos = butter(order, [lo, hi], "band", fs=fs, output="sos") if lo else butter(order, hi, "low", fs=fs, output="sos")
    n = int(2 * fs)
    return sosfiltfilt(sos, np.concatenate([np.repeat(x[:1], n, 0), x, np.repeat(x[-1:], n, 0)]), axis=0)[n:-n]


def prepare(x, key=None, band=None, order=4):
    """a trial as recorded, [T, 5, 3] in g at 1000/9 Hz -> the decoder's input [300, 15]: 100 Hz, the first 3 s,
    each channel less its mean over sqrt(sd^2 + 0.01^2). As the decoder project's preprocessing v2 (its feat_v2),
    which filters nothing. With a band (low, high) in Hz, only that part of the recording, before all this."""
    x = np.asarray(x, float).reshape(len(x), -1)
    if key in BROKEN:
        x = x[:int(round(BROKEN[key] * 1000 / 9))]
    if band:
        x = bandpass(x, band, order)
    x = resample_poly(x, 9, 10, axis=0, padtype="line")[:300]
    n = len(x)
    if n < 300:
        if key not in BROKEN:
            raise ValueError(f"{key}: {n} samples at 100 Hz, shorter than 3 s")
        tail, rng = x[-10:], np.random.default_rng(0)
        x = np.concatenate([x, tail.mean(0) + tail.std(0, ddof=1) * rng.standard_normal((300 - n, x.shape[1]))])
    mu, sd = x[:n].mean(0), x[:n].std(0, ddof=1)
    return ((x - mu) / (np.sqrt(sd ** 2 + 0.01 ** 2) + 1e-8)).astype(np.float32)


def recordings(name):
    """every word trial of a gyrofit cache (meas.npz: as recorded; prep_artic.npz: read glitches replaced):
    {(person, session, number): [T, 5, 3] g}"""
    meta = np.load(f"{CACHE}/meas.npz", allow_pickle=True)["meta"]
    z = np.load(f"{CACHE}/{name}.npz", allow_pickle=True)
    acc, off = z["acc"], np.r_[0, np.cumsum(z["lens"])]
    assert len(off) == len(meta) + 1
    return {(m[0], int(m[1]), int(m[2])): acc[off[i]:off[i + 1]] for i, m in enumerate(meta)}
