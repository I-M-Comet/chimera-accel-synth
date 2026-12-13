"""alpha from the accelerometer alone, the gyro alone, and both (the sum of the two mean r), each
fitted on sessions 1-5; every one scored on sessions 6-7 by both signals (acc: mean per-axis r and
r - null, span on span; gyro: mean per-axis r). Saves orient_joint.csv (alpha per person x sensor)."""
import os
import numpy as np
from paths import DATA, RESULTS, CACHE, ARTIC  # noqa: F401
import pandas as pd
from orient_core import *  # noqa: F401,F403
rows = []
for sj in np.unique(subj):
    for s in range(5):
        idx = np.flatnonzero(subj == sj)
        R = rots(n[idx, s])
        rs = acc_r(R, z["M"][idx, s], z["Syy"][idx, s], z["Smm"][idx, s])
        rn = acc_r(R, z["Mn"][idx, s], z["Syyn"][idx, s], z["Smm"][idx, s])
        rg = gyro_r(R, s, idx)
        g_ok = ok[idx, s]
        tr, te = sess[idx] <= 5, sess[idx] >= 6
        ca = np.nanmean(rs[:, tr], axis=(1, 2))
        cg = np.nanmean(rg[:, tr & g_ok], axis=(1, 2))
        pick = {"0": 180, "acc": int(np.argmax(ca)), "gyro": int(np.argmax(cg)), "joint": int(np.argmax(ca + cg))}
        row = dict(subject=sj, sensor=SENS[s])
        for k, a in pick.items():
            row[f"alpha_{k}"] = float(np.degrees(A[a]))
            row[f"acc_{k}"] = float(np.nanmean(rs[a, te]))
            row[f"accnull_{k}"] = float(np.nanmean(rs[a, te]) - np.nanmean(rn[a, te]))
            row[f"gyro_{k}"] = float(np.nanmean(rg[a][te & g_ok]))
        # joint alpha on all sessions, and per session (stability)
        allj = int(np.argmax(np.nanmean(rs, axis=(1, 2)) + np.nanmean(rg[:, g_ok], axis=(1, 2))))
        row["alpha_joint_all"] = float(np.degrees(A[allj]))
        per = []
        for se in range(1, 8):
            m = sess[idx] == se
            per.append(float(np.degrees(A[int(np.argmax(np.nanmean(rs[:, m], axis=(1, 2)) + np.nanmean(rg[:, m & g_ok], axis=(1, 2))))])))
        row["joint_sessions"] = per
        rows.append(row)
T = pd.DataFrame(rows)
T.to_csv(os.path.join(CACHE, "orient_joint.csv"), index=False)
pd.set_option("display.width", 250)
cols = ["subject", "sensor"] + [f"alpha_{k}" for k in ("acc", "gyro", "joint")]
print(T[cols + ["alpha_joint_all"]].to_string(index=False))
print("\nper-session joint alpha:")
for _, r in T.iterrows():
    print(f"  {r.subject:5s} {r.sensor}: " + " ".join(f"{v:5.0f}" for v in r.joint_sessions))
print("\ntest (sessions 6-7), mean over people; columns: alpha from -> score")
for name, pre in (("acc r", "acc_"), ("acc r - null", "accnull_"), ("gyro r", "gyro_")):
    print(f"\n{name}")
    print(T.groupby("sensor")[[pre + k for k in ("0", "acc", "gyro", "joint")]].mean().round(3).to_string())
    print("  all", T[[pre + k for k in ("0", "acc", "gyro", "joint")]].mean().round(3).to_dict())
