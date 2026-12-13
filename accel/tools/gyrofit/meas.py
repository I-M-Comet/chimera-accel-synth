"""Measured board rotation per word trial: gyro X, Y (channels 4, 5; 131 counts per deg/s, the
+-250 deg/s range; channel 3 is the chip's temperature, gyro Z was not saved), the speech span as
compare.py finds it. Caches everything to meas.npz for the fit."""
import os, sys
import numpy as np
import scipy.io as sio

from paths import DATA, RESULTS, CACHE, ARTIC  # noqa: E402,F401  (puts accel/tools on the path)
import compare as C  # noqa: E402

DATA = DATA
FS = 111.0
GYRO_LSB_PER_DPS = 131.0

rows, acc, gyro = [], [], []
for tr in C.trials(DATA, ["word"], None, None):
    d = sio.loadmat(tr["path"])["save_data"].astype(float)
    a = np.transpose(d[:, :3, :] / C.LSB_PER_G, (2, 0, 1))         # [T, 5, 3] g
    g = np.transpose(d[:, 4:6, :] / GYRO_LSB_PER_DPS, (2, 0, 1))    # [T, 5, 2] deg/s (X, Y)
    sat = (np.abs(d[:, 4:6, :]) >= 32767).any(axis=(1, 2))           # per sensor
    env = C.envelope(C.bandpass(a, FS, 0.3, 20.0), FS)
    m0, m1, _, _ = C.span(env, FS, 0.3, 0.3)
    rows.append((tr["subject"], tr["session"], tr["number"], tr["content"], m0, m1, len(a), *sat))
    acc.append(a.astype(np.float32))
    gyro.append(g.astype(np.float32))

meta = np.array(rows, dtype=object)
lens = np.array([len(x) for x in acc])
np.savez_compressed(os.path.join(CACHE, "meas.npz"), meta=meta, acc=np.concatenate(acc), gyro=np.concatenate(gyro), lens=lens)
print(len(rows), "trials;", "saturated per sensor:", [int(meta[:, 7 + s].astype(bool).sum()) for s in range(5)])
