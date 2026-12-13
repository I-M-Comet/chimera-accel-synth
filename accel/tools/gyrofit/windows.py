"""The measured gyro angle and the engine's regressors per word trial (prep.npz), band-passed (LO, HI
environment variables, Hz; default 0.3-8) and cut to the span +- 0.4 s; with a null partner per
trial (another trial's regressors, stretched to this one's window). Imported by the fit scripts:
`from windows import *`."""

import os, sys
import numpy as np

from paths import DATA, RESULTS, CACHE, ARTIC  # noqa: E402,F401  (puts accel/tools on the path)
import compare as C  # noqa: E402

FS = 111.0
BAND = (float(os.environ.get("LO", 0.3)), float(os.environ.get("HI", 8.0)))
z = np.load(os.path.join(CACHE, "prep.npz"), allow_pickle=True)
meas, reg, proj, trial, ok, subj, lens, cols = (z[k] for k in ("meas", "reg", "proj", "trial", "ok", "subj", "lens", "cols"))
cols = list(cols)
offs = np.r_[0, np.cumsum(lens)]
DEG = 180 / np.pi
ANG = {"phi", "tan1", "tan3", "chord1", "chord3"}
rng = np.random.default_rng(1)

# band-pass per trial, keep the windows
W = []  # (meas [L, 5, 2], reg [L, ncol])
for i in range(len(lens)):
    m = C.bandpass(meas[offs[i]:offs[i + 1]].astype(float), FS, *BAND)
    r = reg[offs[i]:offs[i + 1]].astype(float).copy()
    for c, name in enumerate(cols):
        if name in ANG:
            r[:, c] *= DEG
    r = C.bandpass(r, FS, *BAND)
    l0, l1 = int(trial[i, 0]), int(trial[i, 1])
    W.append((m[l0:l1], r[l0:l1]))
partner = (np.arange(len(lens)) + rng.integers(1, len(lens), len(lens))) % len(lens)


