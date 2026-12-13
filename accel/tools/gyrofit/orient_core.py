"""Shared by the orient scripts: prep_orient.npz, the alpha grid, and per-axis r (accelerometer, gyro)
for the synthetic turned by alpha about each trial's measured gravity direction."""

import os
import numpy as np
from paths import DATA, RESULTS, CACHE, ARTIC  # noqa: F401
import pandas as pd

z = np.load(os.path.join(CACHE, "prep_orient.npz"), allow_pickle=True)
key, ok = z["key"], z["ok"]
subj = np.array([k[0] for k in key]); sess = np.array([int(k[1]) for k in key])
n = z["n"]                                                     # [T, 5, 3]
A = np.radians(np.arange(-180, 180, 1.0))
SENS = ["S1", "S2", "S3", "S4", "S5"]


def rots(nv):
    """[len(A), T, 3, 3]: rotation by each alpha about each trial's n (Rodrigues)"""
    K = np.zeros(nv.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -nv[..., 2], nv[..., 1], -nv[..., 0]
    K = K - np.swapaxes(K, -1, -2)
    s, c = np.sin(A)[:, None, None, None], np.cos(A)[:, None, None, None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def acc_r(R, M, Syy, Smm):
    """[len(A), T, 3] per-axis r with the synthetic turned by R: cov = diag(M R^T), var = diag(R Syy R^T)"""
    cov = np.einsum("tjc,atjc->atj", M, R)
    var = np.einsum("atjc,tcd,atjd->atj", R, Syy, R)
    return cov / np.sqrt(np.maximum(var, 1e-30) * np.diagonal(Smm, axis1=1, axis2=2)[None])


def gyro_r(R, s, idx):
    """[len(A), T, 2] per-axis r of the gyro angle against the model's turn and twist, turned by R"""
    c = np.einsum("atjc,tc->atj", R, z["vt"][idx, s])[..., :2]
    e = np.einsum("atjc,tc->atj", R, z["vw"][idx, s])[..., :2]
    K, G, m2 = z["gK"][idx, s], z["gG"][idx, s], z["gm2"][idx, s]
    cov = c * K[None, :, :, 0] + e * K[None, :, :, 1]
    var = c ** 2 * G[None, :, 0, 0, None] + 2 * c * e * G[None, :, 0, 1, None] + e ** 2 * G[None, :, 1, 1, None]
    return cov / np.sqrt(np.maximum(var, 1e-30) * m2[None])


