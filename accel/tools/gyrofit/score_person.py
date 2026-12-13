"""The accelerometer on sessions 6-7 (everything fitted on 1-5), word trials, span on span and fitted
timing, as compare.py scores it (mean per-axis r, r - null):
  model         the current model (LIP_TILT, the board axes as they are)
  model+alpha   each board turned by its person's alpha about gravity (orient_joint.csv)
  shared+alpha  lip gains refitted on everyone, with alpha
  person+alpha  each person's own lip gains, with alpha
  person        each person's own lip gains, no alpha
Writes score_person.csv (per person x sensor x axis: r, r - null, fitted r, RMS ratio) and prints the summaries."""
import numpy as np
import pandas as pd
from paths import CACHE  # noqa: F401
from scipy.stats import wilcoxon

z = np.load(f"{CACHE}/prep_orient.npz", allow_pickle=True)
p = np.load(f"{CACHE}/prep_person.npz")
key = z["key"]
subj = np.array([k[0] for k in key]); sess = np.array([int(k[1]) for k in key])
ALPHA = pd.read_csv(f"{CACHE}/orient_joint.csv").set_index(["subject", "sensor"]).alpha_joint
SENS = ["S1", "S2", "S3", "S4", "S5"]
test = sess >= 6


def rot(nv, a):
    """[T, 3, 3]: rotation by a (rad) about each trial's unit n"""
    K = np.zeros(nv.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -nv[..., 2], nv[..., 1], -nv[..., 0]
    K = K - np.swapaxes(K, -1, -2)
    return np.eye(3) + np.sin(a)[:, None, None] * K + (1 - np.cos(a))[:, None, None] * (K @ K)


def r_axes(M, Syy, Smm, R):
    cov = np.einsum("tjc,tjc->tj", M, R)
    var = np.einsum("tjc,tcd,tjd->tj", R, Syy, R)
    mm = np.diagonal(Smm, axis1=1, axis2=2)
    return cov / np.sqrt(np.maximum(var, 1e-30) * mm), np.sqrt(var / mm)


def stats(src, pre, use_alpha):
    """[T, 5, 3] r (span), r null, r fitted"""
    out = {k: np.empty((len(key), 5, 3)) for k in ("r", "null", "fit", "ratio")}
    for s in range(5):
        a = np.array([np.radians(ALPHA[(sj, SENS[s])]) if use_alpha else 0.0 for sj in subj])
        R = rot(z["n"][:, s], a)
        g = (lambda k: src[f"{pre}{k}"][:, s]) if pre else (lambda k: src[k][:, s])
        Smm = z["Smm"][:, s]
        out["r"][:, s], out["ratio"][:, s] = r_axes(g("M"), g("Syy"), Smm, R)
        out["null"][:, s] = r_axes(g("Mn"), g("Syyn"), Smm, R)[0]
        out["fit"][:, s] = r_axes(g("Mf"), g("Syyf"), Smm, R)[0]
    return out


V = {"model": stats(z, "", False), "model+alpha": stats(z, "", True), "shared+alpha": stats(p, "shared_", True),
     "person+alpha": stats(p, "person_", True), "person": stats(p, "person_", False)}
rows = []
for name, st in V.items():
    for s in range(5):
        for j, ax in enumerate("xyz"):
            for sj in np.unique(subj):
                m = test & (subj == sj)
                rows.append(dict(variant=name, sensor=SENS[s], axis=ax, subject=sj, r=np.nanmean(st["r"][m, s, j]),
                                 r_null=np.nanmean(st["r"][m, s, j] - st["null"][m, s, j]), r_fit=np.nanmean(st["fit"][m, s, j]), rms_ratio=np.nanmedian(st["ratio"][m, s, j])))
T = pd.DataFrame(rows)
T.to_csv(f"{CACHE}/score_person.csv", index=False)
order = list(V)
pd.set_option("display.width", 250)
print("sessions 6-7, word trials; mean over people and the sensor's 3 axes\n")
for col, lab in (("r", "r (span on span)"), ("r_null", "r - null (span on span)"), ("r_fit", "r (fitted timing)")):
    t = T.pivot_table(index="sensor", columns="variant", values=col)[order]
    t.loc["S1-S3"] = T[T.sensor.isin(["S1", "S2", "S3"])].pivot_table(columns="variant", values=col)[order].iloc[0]
    t.loc["all"] = T.pivot_table(columns="variant", values=col)[order].iloc[0]
    print(lab); print(t.round(3).to_string()); print()
print("r - null per axis, S1-S3 (span on span):")
print(T[T.sensor.isin(["S1", "S2", "S3"])].pivot_table(index=["sensor", "axis"], columns="variant", values="r_null")[order].round(3).to_string())
print("\nRMS synthetic / measured per axis, S1-S3 (median over trials, mean over people):")
print(T[T.sensor.isin(["S1", "S2", "S3"])].pivot_table(index=["sensor", "axis"], columns="variant", values="rms_ratio")[order].round(2).to_string())
print("\nr - null per person, S1-S3 (span on span):")
print(T[T.sensor.isin(["S1", "S2", "S3"])].pivot_table(index="subject", columns="variant", values="r_null")[order].round(3).to_string())
# paired over trials: S1-S3's 9 axes, r - null
d = {k: np.nanmean((st["r"] - st["null"])[test][:, :3], axis=(1, 2)) for k, st in V.items()}
f = {k: np.nanmean(st["fit"][test][:, :3], axis=(1, 2)) for k, st in V.items()}
for a, b in (("model+alpha", "model"), ("shared+alpha", "model+alpha"), ("person+alpha", "shared+alpha"), ("person+alpha", "model")):
    print(f"\n{a} vs {b} (S1-S3, test trials): r - null {np.mean(d[a] - d[b]):+.3f}, higher in {100 * np.mean(d[a] > d[b]):.0f}% "
          f"(Wilcoxon p {wilcoxon(d[a], d[b]).pvalue:.1g});  fitted r {np.mean(f[a] - f[b]):+.3f}, higher in {100 * np.mean(f[a] > f[b]):.0f}%")
