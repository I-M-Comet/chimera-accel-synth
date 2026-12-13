"""Each board's rotation alpha about the measured gravity direction (the one rotation gravity
alignment leaves free), per person x sensor, from the accelerometer (word trials, the current
model): alpha maximising the mean per-axis r (span on span), fitted on sessions 1-5, tested on 6-7.
The gyro is the independent check (it played no part in the fit). Also alpha per session, for
whether it holds still (the boards were attached once)."""
from orient_core import *  # noqa: F401,F403

# check: alpha = 0 reproduces compare_lip's r and r_fit
tri = pd.read_csv(f"{RESULTS}/compare_lip/trials.csv")
tri = tri[(tri.kind == "word") & (tri.axis != "mag")].set_index(["subject", "session", "number", "sensor", "axis"])
I0 = np.eye(3)[None, None].repeat(len(key), 1)
chk = []
for s in range(5):
    r0 = acc_r(I0, z["M"][:, s], z["Syy"][:, s], z["Smm"][:, s])[0]
    rf = acc_r(I0, z["Mf"][:, s], z["Syyf"][:, s], z["Smm"][:, s])[0]
    for i in range(0, len(key), 97):
        for j, ax in enumerate("xyz"):
            row = tri.loc[(key[i][0], int(key[i][1]), int(key[i][2]), SENS[s], ax)]
            chk.append((r0[i, j] - row.r, rf[i, j] - row.r_fit))
chk = np.abs(np.array(chk))
print(f"check vs compare_lip trials.csv: max |r diff| {chk[:, 0].max():.4f}, |r_fit diff| {chk[:, 1].max():.4f} (n {len(chk)})")

rows, persess = [], []
rng = np.random.default_rng(3)
for sj in np.unique(subj):
    for s in range(5):
        idx = np.flatnonzero(subj == sj)
        R = rots(n[idx, s])
        rs = acc_r(R, z["M"][idx, s], z["Syy"][idx, s], z["Smm"][idx, s])        # [A, T, 3]
        rf = acc_r(R, z["Mf"][idx, s], z["Syyf"][idx, s], z["Smm"][idx, s])
        rn = acc_r(R, z["Mn"][idx, s], z["Syyn"][idx, s], z["Smm"][idx, s])
        g_ok = ok[idx, s]
        rg = gyro_r(R, s, idx)
        tr, te = sess[idx] <= 5, sess[idx] >= 6
        obj = np.nanmean(rs[:, tr], axis=(1, 2))
        a_tr = int(np.argmax(obj))
        a_all = int(np.argmax(np.nanmean(rs, axis=(1, 2))))
        a0 = 180                                                                  # alpha = 0
        boots = [int(np.argmax(np.nanmean(rs[:, b], axis=(1, 2)))) for b in (rng.integers(0, len(idx), len(idx)) for _ in range(200))]
        bd = (np.degrees(A[boots]) - np.degrees(A[a_all]) + 180) % 360 - 180
        ga = int(np.argmax(np.nanmean(rg[:, g_ok], axis=(1, 2))))
        for se in range(1, 8):
            m = sess[idx] == se
            persess.append(dict(subject=sj, sensor=SENS[s], session=se, alpha=float(np.degrees(A[int(np.argmax(np.nanmean(rs[:, m], axis=(1, 2))))]))))
        tilt = float(np.degrees(np.arccos(abs(np.median(n[idx, s, 0])))))
        rows.append(dict(
            subject=sj, sensor=SENS[s], gravity_from_X=tilt,
            alpha_all=float(np.degrees(A[a_all])), ci_lo=float(np.degrees(A[a_all]) + np.percentile(bd, 2.5)),
            ci_hi=float(np.degrees(A[a_all]) + np.percentile(bd, 97.5)), alpha_train=float(np.degrees(A[a_tr])),
            alpha_gyro=float(np.degrees(A[ga])),
            **{f"test_r_{ax}_0": float(np.nanmean(rs[a0, te, j])) for j, ax in enumerate("xyz")},
            **{f"test_r_{ax}_a": float(np.nanmean(rs[a_tr, te, j])) for j, ax in enumerate("xyz")},
            test_span_0=float(np.nanmean(rs[a0, te])), test_span_a=float(np.nanmean(rs[a_tr, te])),
            test_null_0=float(np.nanmean(rn[a0, te])), test_null_a=float(np.nanmean(rn[a_tr, te])),
            test_fit_0=float(np.nanmean(rf[a0, te])), test_fit_a=float(np.nanmean(rf[a_tr, te])),
            gyro_0=float(np.nanmean(rg[a0][g_ok])), gyro_a=float(np.nanmean(rg[a_tr][g_ok])),
            gyro_test_0=float(np.nanmean(rg[a0][g_ok & te])), gyro_test_a=float(np.nanmean(rg[a_tr][g_ok & te])),
        ))
        np.save(os.path.join(CACHE, f"curve_{sj}_{SENS[s]}.npy"), np.stack([obj, np.nanmean(rs[:, te], axis=(1, 2)), np.nanmean(rg[:, g_ok], axis=(1, 2))]))

T = pd.DataFrame(rows)
P = pd.DataFrame(persess).pivot_table(index=["subject", "sensor"], columns="session", values="alpha")
T.to_csv(os.path.join(CACHE, "orient.csv"), index=False)
P.to_csv(os.path.join(CACHE, "orient_sessions.csv"))
pd.set_option("display.width", 250)
print("\nalpha (deg; + = right-handed about the measured gravity direction), its 95% bootstrap CI over trials, train-only (s1-5) fit, the gyro's own best;")
print("test = sessions 6-7: mean per-axis r (span on span), null, fitted timing, gyro r — at alpha 0 and at the train alpha\n")
print(T[["subject", "sensor", "gravity_from_X", "alpha_all", "ci_lo", "ci_hi", "alpha_train", "alpha_gyro",
         "test_span_0", "test_span_a", "test_null_0", "test_null_a", "test_fit_0", "test_fit_a", "gyro_test_0", "gyro_test_a"]].round(3).to_string(index=False))
print("\nalpha per session (deg):\n" + P.round(0).to_string())
print("\nper axis (test, span on span) at 0 -> alpha:")
print(T[["subject", "sensor"] + [f"test_r_{a}_{w}" for a in "xyz" for w in "0a"]].round(3).to_string(index=False))
print("\nmean over people:")
print(T.groupby("sensor")[["alpha_all", "test_span_0", "test_span_a", "test_null_0", "test_null_a", "test_fit_0", "test_fit_a", "gyro_test_0", "gyro_test_a"]].mean().round(3).to_string())
print("\nall 25:", T[["test_span_0", "test_span_a", "test_null_0", "test_null_a", "test_fit_0", "test_fit_a", "gyro_test_0", "gyro_test_a"]].mean().round(3).to_dict())
