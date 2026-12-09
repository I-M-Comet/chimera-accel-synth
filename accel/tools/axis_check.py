"""
Which way does each board's Y point? The recordings against the two choices, using the motion during speech.

    python accel/tools/axis_check.py --data <recordings> --synth <synth-batch out> --out <png> [--trials 1000]

A: Y towards the connector (as accel/src/sensors.ts, Y_TOWARDS_CONNECTOR = 1; right-handed with X = Y x Z)
C: Y away from it (Y_TOWARDS_CONNECTOR = -1; X and Z the same, so the triad is left-handed)

On the lip sensors (S1-S3) Y lies across gravity, so its rest value is ~0 g whichever way it points and
says nothing; but a tilt changes the axis across gravity the most, so the motion shows the sign. Per
word trial (random --trials, those with 0.5 s before and 1.5 s after the measured speech onset):
both band-passed 0.3-20 Hz (gravity's DC out), no gravity alignment (a rotation can't undo one axis'
sign), the model re-timed span on span (compare.py's steps 1-2). The trials are averaged aligned at
the measured onset, so what each word does alike is left; r of the mean waveforms per axis, under A
(under C only the y column changes sign). A rests on the model's motion being right: the axes the
Y sign doesn't touch (x, z) show where it is.

Prints the rest gravity angle (model vs recording) under A and C and the mean waveforms' r, and
draws the mean waveforms (measured, model under A, and under C on y).
"""
from __future__ import annotations

import argparse
import os
import sys
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare as C  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="the recordings' folder (word/, sentence/)")
    p.add_argument("--synth", required=True, help="synth-batch.ts's output folder")
    p.add_argument("--out", required=True, help="the figure (png)")
    p.add_argument("--fs", type=float, default=111.0)
    p.add_argument("--trials", type=int, default=1000, help="word trials drawn at random")
    p.add_argument("--seed", type=int, default=5)
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    fs = args.fs
    a = types.SimpleNamespace(fs=fs, band=[0.3, 20.0], frac=0.3, gap=0.3, pad=0.15, max_lag=0.1, no_align=True, no_fit=True,
                              fit_scale=1.25, fit_shift=0.2, fit_steps=5)
    rates = C.Rates([args.synth], fs, (0.3, 20.0), 0.3, 0.3)
    syn = rates.syns[0]
    trs = list(C.trials(args.data, ["word"], None, None))
    pick = np.random.default_rng(args.seed).choice(len(trs), min(args.trials, len(trs)), replace=False)
    pre, post = int(0.5 * fs), int(1.5 * fs)
    flip = np.array([1.0, -1.0, 1.0])
    M, S, angA, angC = [], [], [], []
    for i in pick:
        tr = trs[i]
        meas = C.load_measured(tr["path"])
        gm = C.gravity_dirs(meas)
        gs = C.gravity_dirs(syn.natural(tr["content"]))
        angA.append(np.degrees(np.arccos(np.clip((gm * gs).sum(1), -1, 1))))
        angC.append(np.degrees(np.arccos(np.clip((gm * gs * flip).sum(1), -1, 1))))
        res = C.analyse(tr, meas, rates, [tr["content"]], None, a)
        b0 = res["bursts"][0][0]
        if b0 - pre < 0 or b0 + post > len(res["mbp"]):
            continue
        M.append(res["mbp"][b0 - pre:b0 + post])
        S.append(res["sbp"][b0 - pre:b0 + post])
    M, S = np.array(M) * 1000, np.array(S) * 1000  # mg [trial, time, sensor, axis]
    n = len(M)
    mm, sm = M.mean(0), S.mean(0)
    r = np.array([[C.pearson(mm[:, s, j], sm[:, s, j]) for j in range(3)] for s in range(5)])

    print(f"rest gravity, model vs recording (deg, median over {len(pick)} trials):")
    print("  A (Y towards the connector): " + "  ".join(f"{s} {v:.0f}" for s, v in zip(C.SENSORS, np.median(angA, 0))))
    print("  C (Y away from it):          " + "  ".join(f"{s} {v:.0f}" for s, v in zip(C.SENSORS, np.median(angC, 0))))
    print(f"\nmean waveforms aligned at the measured onset ({n} trials), r measured vs model under A (C: y negated):")
    for s in range(5):
        ky = int(np.argmax(np.abs(mm[:, s, 1])))
        ks = int(np.argmax(np.abs(sm[:, s, 1])))
        print(f"  {C.SENSORS[s]}  x {r[s, 0]:+.2f}  y {r[s, 1]:+.2f}  z {r[s, 2]:+.2f}   "
              f"y's largest excursion: measured {mm[ky, s, 1]:+.0f} mg, model {sm[ks, s, 1]:+.0f} mg")

    t = np.arange(-pre, post) / fs
    fig, axs = plt.subplots(5, 3, figsize=(15, 14), sharex=True)
    for s in range(5):
        for j, ax in enumerate(C.AXES):
            A_ = axs[s, j]
            se = M[:, :, s, j].std(0) / np.sqrt(n)
            A_.fill_between(t, mm[:, s, j] - 2 * se, mm[:, s, j] + 2 * se, color="0.8")
            A_.plot(t, mm[:, s, j], color="k", lw=1.4, label="measured (mean ± 2 SE)")
            A_.plot(t, sm[:, s, j], color=C.COLORS[s], lw=1.4, label="model, A: Y towards the connector")
            if ax == "y":
                A_.plot(t, -sm[:, s, j], color=C.COLORS[s], lw=1.2, ls="--", label="model, C: Y away from it")
            A_.set_title(f"{C.SENSORS[s]} {ax}   r of the means: A {r[s, j]:+.2f}" + (f", C {-r[s, j]:+.2f}" if ax == "y" else ""), fontsize=9)
            A_.axvline(0, color="gray", lw=0.6)
            A_.axhline(0, color="gray", lw=0.4)
            A_.tick_params(labelsize=7)
            if j == 0:
                A_.set_ylabel("mg", fontsize=8)
            if s == 4:
                A_.set_xlabel("time from the measured speech onset (s)", fontsize=8)
            if s == 0:
                A_.legend(fontsize=7, loc="upper left")
    fig.suptitle(f"word trials ({n}, random), aligned at each trial's measured speech onset; 0.3-20 Hz (gravity's DC out), "
                 f"no gravity alignment;\nthe model re-timed span on span onto each trial. Under C only the y column flips (dashed).", fontsize=11)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=90, bbox_inches="tight")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
