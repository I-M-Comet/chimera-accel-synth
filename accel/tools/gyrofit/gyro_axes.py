"""Which accelerometer axis does each gyro channel (4, 5) turn about? Each channel regressed on all
three components of omega_perp = du/dt x u (band 0.3-6 Hz): coefficients, R2; and the R2 of each
component alone. Rows: sensor, channel."""
import numpy as np
from paths import DATA, RESULTS, CACHE, ARTIC  # noqa: F401
from scipy.signal import butter, sosfiltfilt
FS = 111.0
z = np.load(f"{CACHE}/meas.npz", allow_pickle=True)
meta, acc, gyro, lens = z["meta"], z["acc"], z["gyro"], z["lens"]
offs = np.r_[0, np.cumsum(lens)]
lp = butter(4, 6.0, fs=FS, output="sos"); bp = butter(2, [0.3, 6.0], btype="band", fs=FS, output="sos")
W = [[] for _ in range(5)]; Gy = [[] for _ in range(5)]
for i in range(0, len(meta), 2):
    a = sosfiltfilt(lp, acc[offs[i]:offs[i + 1]].astype(float), axis=0)
    u = a / np.linalg.norm(a, axis=-1, keepdims=True)
    w = sosfiltfilt(bp, np.cross(np.gradient(u, 1 / FS, axis=0), u), axis=0)
    g = sosfiltfilt(bp, np.radians(gyro[offs[i]:offs[i + 1]].astype(float)), axis=0)
    for s in range(5):
        if not meta[i, 7 + s]:
            W[s].append(w[:, s]); Gy[s].append(g[:, s])
for s in range(5):
    X = np.concatenate(W[s]); Y = np.concatenate(Gy[s])
    for d in range(2):
        y = Y[:, d]
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        r2 = 1 - ((y - X @ b) ** 2).sum() / (y ** 2).sum()
        single = [np.corrcoef(X[:, j], y)[0, 1] for j in range(3)]
        print(f"S{s+1} ch{4+d}: coef on (X,Y,Z) {np.round(b, 2)}  R2 {r2:.2f}   r with X {single[0]:+.2f}, Y {single[1]:+.2f}, Z {single[2]:+.2f}")
