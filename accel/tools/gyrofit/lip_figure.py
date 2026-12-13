"""Before/after figure for chosen word trials: S1-S3 accelerometer axes (measured, model before the lip
rotation, model after; compare.py's own analyse(): re-timed, fitted, gravity-aligned, band-passed) and the
board's rotation (measured gyro angle vs the model's turn/twist on the same axis).

    python fig.py OUT.png SUBJ:SESSION:NUMBER [...]
"""
import argparse, os, sys
import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paths import DATA, RESULTS, CACHE, ARTIC  # noqa: E402,F401  (puts accel/tools on the path)
import compare as C  # noqa: E402

DATA = DATA
RES = f"{RESULTS}/synth"
FS = 111.0
a = argparse.Namespace(fs=FS, band=[0.3, 20.0], frac=0.3, gap=0.3, pad=0.15, max_lag=0.1, no_align=False,
                       no_fit=False, fit_scale=1.25, fit_shift=0.2, fit_steps=5)
syn_b = C.Rates([f"{RES}/male"], FS, (0.3, 20.0), 0.3, 0.3)
syn_n = C.Rates([f"{RES}/male_lip"], FS, (0.3, 20.0), 0.3, 0.3)
cz = syn_n.syns[0].axes0[:, :, 2]
GYRO_AXIS = {0: 1, 1: 0, 2: 1}            # the axis each board mostly turns about: S1 Y, S2 X, S3 Y
INK, BEFORE, AFTER = "#1f1f1f", "#9a9a9a", "#d0542c"


def find(subj, sess, num):
    for tr in C.trials(DATA, ["word"], [subj], [sess]):
        if tr["number"] == num:
            return tr
    raise KeyError((subj, sess, num))


def rotation(tr, res, syn, meas_raw, s):
    """measured gyro angle and the model's angle on gyro axis GYRO_AXIS[s] (deg), 0.3-8 Hz, measured clock"""
    d = sio.loadmat(tr["path"])["save_data"].astype(float)
    g = d[s, 4 + GYRO_AXIS[s], :] / 131.0
    meas = np.cumsum(g - np.median(g)) / FS
    row = res["rows"][0]
    (m0, m1), = res["bursts"]
    one, nat, s0, s1 = syn.pick(tr["content"], m1 - m0)
    k = (m1 - m0) / max(1, s1 - s0) * row["fit_scale"]
    t = np.arange(len(meas)) / FS
    tau = (s0 + s1) / 2 / FS + (t - (m0 + m1) / 2 / FS - row["fit_shift_s"]) / k
    T, _, turn, twist = one.paths(tr["content"])
    tc = np.clip(tau, 0, T)
    gm, gs = C.gravity_dirs(meas_raw), C.gravity_dirs(nat)
    R = C.rot_between(gs[s], gm[s])
    ax = GYRO_AXIS[s]
    model = np.degrees(turn(tc)[:, s] * (R @ cz[s])[ax] + twist(tc)[:, s] * R[ax, 0])
    bp = lambda x: C.bandpass(x[:, None], FS, 0.3, 8.0)[:, 0]
    return t, bp(meas), bp(model)


keys = [tuple(int(v) if i else v for i, v in enumerate(k.split(":"))) for k in sys.argv[2:]]
fig, axs = plt.subplots(3 * len(keys), 4, figsize=(17, 2.15 * 3 * len(keys)), squeeze=False,
                        gridspec_kw=dict(hspace=0.75, wspace=0.22))
for n, key in enumerate(keys):
    tr = find(*key)
    meas_raw = C.load_measured(tr["path"])
    rb = C.analyse(tr, meas_raw, syn_b, [tr["content"]], None, a)
    rn = C.analyse(tr, meas_raw, syn_n, [tr["content"]], None, a)
    t = np.arange(len(rb["mbp"])) / FS
    runs = C._runs(rn["mask"])
    lo, hi = max(0, runs[0][0] / FS - 0.4), min(t[-1], runs[-1][1] / FS + 0.4)
    for s in range(3):
        row = axs[3 * n + s]
        for ai, axn in enumerate(C.AXES):
            ax = row[ai]
            for w0, w1 in runs:
                ax.axvspan(w0 / FS, w1 / FS, color="0.94", zorder=0)
            ax.plot(t, rb["mbp"][:, s, ai] * 1000, color=INK, lw=1.2, label="measured")
            ax.plot(t, rb["fbp"][:, s, ai] * 1000, color=BEFORE, lw=1.1, ls="--", label="model, before")
            ax.plot(t, rn["fbp"][:, s, ai] * 1000, color=AFTER, lw=1.5, label="model, lip rotation")
            r0 = next(r for r in rb["rows"] if r["sensor"] == C.SENSORS[s] and r["axis"] == axn)
            r1 = next(r for r in rn["rows"] if r["sensor"] == C.SENSORS[s] and r["axis"] == axn)
            ax.set_title(f"S{s + 1} {axn} (mg)   r {r0['r_fit']:+.2f} → {r1['r_fit']:+.2f}   rms {r0['rms_meas_g'] * 1000:.0f} | {r0['rms_synth_g'] * 1000:.0f} → {r1['rms_synth_g'] * 1000:.0f}", fontsize=8.5, loc="left")
            ax.set_xlim(lo, hi)
        ax = row[3]
        tt, mg, md_b = rotation(tr, rb, syn_b, meas_raw, s)
        _, _, md_n = rotation(tr, rn, syn_n, meas_raw, s)
        sl = slice(int(lo * FS), int(hi * FS))
        rr = lambda x: np.corrcoef(mg[sl], x[sl])[0, 1] if np.std(x[sl]) > 1e-9 else float("nan")
        for w0, w1 in runs:
            ax.axvspan(w0 / FS, w1 / FS, color="0.94", zorder=0)
        ax.plot(tt, mg, color=INK, lw=1.2)
        ax.plot(tt, md_b, color=BEFORE, lw=1.1, ls="--")
        ax.plot(tt, md_n, color=AFTER, lw=1.5)
        ax.set_title(f"S{s + 1} rotation about gyro {'XY'[GYRO_AXIS[s]]} (deg)   r {rr(md_b):+.2f} → {rr(md_n):+.2f}", fontsize=8.5, loc="left")
        ax.set_xlim(lo, hi)
        for x in row:
            x.tick_params(labelsize=7.5)
            for sp in ("top", "right"):
                x.spines[sp].set_visible(False)
            x.grid(axis="y", color="0.9", lw=0.6)
    axs[3 * n][0].annotate(f"{tr['subject']}  session {tr['session']} #{tr['number']}  \"{tr['content']}\"  /{syn_n.transcription(tr['content'])}/",
                           xy=(0, 1.32), xycoords="axes fraction", fontsize=11, fontweight="bold")
axs[0][2].legend(*axs[0][0].get_legend_handles_labels(), loc="lower right", bbox_to_anchor=(2.25, 1.28), ncol=3, fontsize=9, frameon=False)
axs[-1][1].set_xlabel("time (s, measured clock); grey band: where r is computed", fontsize=8.5)
fig.savefig(sys.argv[1], dpi=110, bbox_inches="tight")
print("wrote", sys.argv[1])
