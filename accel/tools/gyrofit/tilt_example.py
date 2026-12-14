"""One word, step by step, through the fitted board tilt (docs/accel.md 14.8): the numbers behind the
explainer deck's walk-through. Same per-trial steps as fit_tilt12.py, for one sensor and session.

    python accel/tools/gyrofit/tilt_example.py [--sensor S1] [--session 6] [--subject HHJ --number 1]

Per trial of the session: the sensor's measured 0.3-2 Hz reading, the model before the tilt
(results/synth/male_lip) and after it (male_tilt), each on the recording's clock and turned onto the
recording's board by the trial's gravity alignment R, and the tilt the fit predicts (the band-passed
articulators x the fitted gains -> angles -> the reading change per angle). R^2 of each against the
measured band -> <results>/gyrofit/tilt_example_<sensor>_s<session>.csv, with a summary printed.

With --subject and --number, that trial's curves -> tilt_example_<subject>_s<session>_<number>_<sensor>.json:
the bands, the residual (measured - before) and the predicted change, the angles (band-passed, as the
fit sees them, with each articulator's share; and whole, from the syntheses' kin files: the turn
before, the turn and roll after), the phones on the recording's clock, the rest gravity, each
sensor's reading change per degree of nod and of side tilt, and each articulator's usual span.
tilt_figures.py draws them."""
import argparse, json, os
import numpy as np
import pandas as pd

from paths import RESULTS, CACHE  # noqa: E402  (puts accel/tools on the path)
import compare as C  # noqa: E402

FS = 111.0
LO, HI = 0.3, 2.0
SENS = ["S1", "S2", "S3", "S4", "S5"]
GAINS = json.load(open(os.path.join(os.path.dirname(__file__), "..", "..", "src", "articTilt.generated.json"), encoding="utf-8"))
CAND = GAINS["articulators"]
UP = np.array([0.0, 1.0, 0.0])
MG_PER_DEG = 1000.0 * np.pi / 180.0


def r2(meas, model):
    return 1.0 - float(((meas - model) ** 2).sum() / (meas ** 2).sum())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sensor", default="S1", choices=SENS)
    p.add_argument("--session", type=int, default=6)
    p.add_argument("--subject")
    p.add_argument("--number", type=int)
    a = p.parse_args()
    si = SENS.index(a.sensor)
    G = np.radians(np.array([[GAINS["sensors"][a.sensor][ax][k] for ax in ("x", "z")] for k in CAND]))   # [12, 2] rad per unit

    z = np.load(os.path.join(CACHE, "prep_artic.npz"), allow_pickle=True)
    acc, reg, trial, subj, sess, content, lens = (z[k] for k in ("acc", "reg", "trial", "subj", "sess", "content", "lens"))
    keys = list(z["keys"])
    ix = [keys.index(k) for k in CAND]
    offs = np.r_[0, np.cumsum(lens)]
    meta = np.load(os.path.join(CACHE, "meas.npz"), allow_pickle=True)["meta"]
    tri = pd.read_csv(f"{RESULTS}/compare_lip/trials.csv")
    tri = tri[tri.kind == "word"].drop_duplicates(["subject", "session", "number"]).set_index(["subject", "session", "number"])
    old = C.Rates([f"{RESULTS}/synth/male_lip"], FS, (0.3, 20.0), 0.3, 0.3)
    new = C.Rates([f"{RESULTS}/synth/male_tilt"], FS, (0.3, 20.0), 0.3, 0.3)
    axes0 = new.syns[0].axes0                                               # [5, 3 axes, 3 head comps]
    Msens = np.stack([np.cross(axes0[:, c], UP) for c in range(3)], 1)[:, :, [0, 2]]   # [5, 3, 2] g per rad

    def aligned(rates, cont, tr, a_raw, gm):
        """the synthesis on the recording's clock, turned onto the recording's board: ([n, 5, 3] g, R [5, 3, 3], tau)"""
        n = len(a_raw)
        m0, m1 = int(round(tr.meas_start_s * FS)), int(round(tr.meas_end_s * FS))
        one, nat, s0, s1 = rates.pick(cont, m1 - m0)
        R = np.array([C.rot_between(g, h) for g, h in zip(C.gravity_dirs(nat), gm)])
        k = (m1 - m0) / max(1, s1 - s0) * tr.fit_scale
        cs, cb = (s0 + s1) / 2 / FS, (m0 + m1) / 2 / FS
        tau = cs + (np.arange(n) / FS - cb - tr.fit_shift_s) / k
        return np.einsum("tsc,sdc->tsd", one.readings(cont, tau, k), R), R, tau, one

    rows, detail = [], None
    for i in np.flatnonzero(sess == a.session):
        s_, se, num, cont = meta[i][0], int(meta[i][1]), int(meta[i][2]), meta[i][3]
        assert (s_, se, cont) == (subj[i], sess[i], content[i])
        a_raw = acc[offs[i]:offs[i + 1]].astype(float)
        gm = C.gravity_dirs(a_raw)
        tr = tri.loc[(s_, se, num)]
        yo, Ro, _, _ = aligned(old, cont, tr, a_raw, gm)
        yn, _, tau, one = aligned(new, cont, tr, a_raw, gm)
        l0, l1 = trial[i]
        mb = C.bandpass(a_raw, FS, LO, HI)[l0:l1, si] * 1000.0                 # mg [n, 3]
        ob = C.bandpass(yo, FS, LO, HI)[l0:l1, si] * 1000.0
        nb = C.bandpass(yn, FS, LO, HI)[l0:l1, si] * 1000.0
        xb = C.bandpass(reg[offs[i]:offs[i + 1]][:, ix].astype(float), FS, LO, HI)[l0:l1]   # [n, 12]
        V = Ro[si] @ Msens[si] * 1000.0                                          # [3 axes, 2] mg per rad
        ang = xb @ G                                                             # [n, 2] rad (x, z)
        pred = ang @ V.T
        rows.append(dict(subject=s_, number=num, content=cont, rms_mg=float(np.sqrt((mb ** 2).mean())),
                         before=r2(mb, ob), predicted=r2(mb, ob + pred), after=r2(mb, nb)))
        if s_ == a.subject and num == a.number:
            t = np.arange(l0, l1) / FS
            share = {k: np.degrees(xb[:, j, None] * G[j][None, :]) for j, k in enumerate(CAND)}   # [n, 2] deg each
            full = reg[offs[i]:offs[i + 1]][l0:l1][:, ix].astype(float)
            whole = np.degrees((full - full[0]) @ G)                              # [n, 2] deg from the window's start
            Tn = one.paths(cont)[0]
            tc = np.clip(tau[l0:l1], 0, Tn)
            turn_before = np.degrees(old.syns[0].paths(cont)[2](tc)[:, si])
            turn_after = np.degrees(one.paths(cont)[2](tc)[:, si])
            roll_after = np.degrees(one.roll(cont)(tc)[:, si])
            ph = pd.read_csv(os.path.join(one.folder, one.index["items"][cont]["file"]), keep_default_na=False)
            lab = np.array([ph.phone.iloc[int(np.argmin(np.abs(ph.time_s.to_numpy() - x)))] if 0 <= x <= Tn else "" for x in tau[l0:l1]])
            spans, j = [], 0
            while j < len(lab):
                k2 = j
                while k2 + 1 < len(lab) and lab[k2 + 1] == lab[j]:
                    k2 += 1
                if lab[j]:
                    spans.append([lab[j], round(float(t[j]), 3), round(float(t[k2]), 3)])
                j = k2 + 1
            rot_deg = [float(np.degrees(np.arccos(np.clip((np.trace(Ro[s]) - 1) / 2, -1, 1)))) for s in range(5)]
            detail = dict(
                subject=s_, session=se, number=num, content=cont, transcription=one.transcription(cont), sensor=a.sensor,
                t=np.round(t, 4).tolist(), raw_g=np.round(a_raw[l0:l1, si], 4).tolist(),
                measured=np.round(mb, 2).tolist(), before=np.round(ob, 2).tolist(),
                after=np.round(nb, 2).tolist(), residual=np.round(mb - ob, 2).tolist(), predicted=np.round(pred, 2).tolist(),
                angle_band_deg={"x": np.round(np.degrees(ang[:, 0]), 3).tolist(), "z": np.round(np.degrees(ang[:, 1]), 3).tolist()},
                share_band_deg={k: {"x": np.round(v[:, 0], 3).tolist(), "z": np.round(v[:, 1], 3).tolist()} for k, v in share.items()},
                fitted_whole_deg={"x": np.round(whole[:, 0], 3).tolist(), "z": np.round(whole[:, 1], 3).tolist()},
                kin_deg={"turn_before": np.round(turn_before, 3).tolist(), "turn_after": np.round(turn_after, 3).tolist(),
                         "roll_after": np.round(roll_after, 3).tolist()},
                artic={k: np.round(full[:, j], 4).tolist() for j, k in enumerate(CAND)},
                phones=spans,
                rest_gravity_g={"measured": np.round(gm[si], 3).tolist(), "model": np.round(axes0[si] @ UP, 3).tolist()},
                alignment_deg=dict(zip(SENS, np.round(rot_deg, 1).tolist())),
                mg_per_deg={sn: {"z": np.round(Msens[s][:, 1] * MG_PER_DEG, 2).tolist(), "x": np.round(Msens[s][:, 0] * MG_PER_DEG, 2).tolist()}
                            for s, sn in enumerate(SENS)},
                board_axes={sn: np.round(axes0[s], 3).tolist() for s, sn in enumerate(SENS)},
                r2={k: rows[-1][k] for k in ("before", "predicted", "after")},
                # each articulator's usual span in speech (5-95 % over every word trial's window), for "gain x span"
                artic_span={k: round(float(np.subtract(*np.percentile(
                    np.concatenate([reg[offs[q]:offs[q + 1]][trial[q][0]:trial[q][1], ix[j]] for q in range(len(lens))]), [95, 5]))), 4)
                    for j, k in enumerate(CAND)},
            )

    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(CACHE, f"tilt_example_{a.sensor}_s{a.session}.csv"), index=False)
    pd.set_option("display.width", 200)
    print(f"{a.sensor}, session {a.session}: {len(D)} trials. R^2 (%) of the measured 0.3-2 Hz reading, per trial")
    print((D[["before", "predicted", "after"]].describe(percentiles=[0.25, 0.5, 0.75]) * 100).round(1).to_string())
    print("pooled (energy-weighted, as fit_tilt12):", {k: round(100 * (1 - ((1 - D[k]) * D.rms_mg ** 2).sum() / (D.rms_mg ** 2).sum()), 1)
                                                      for k in ("before", "predicted", "after")})
    print("trials up:", int((D.after > D.before).sum()), "of", len(D))
    if a.subject:
        if detail is None:
            raise SystemExit(f"no trial {a.subject} session {a.session} number {a.number}")
        out = os.path.join(CACHE, f"tilt_example_{a.subject}_s{a.session}_{a.number}_{a.sensor}.json")
        json.dump(detail, open(out, "w", encoding="utf-8"), ensure_ascii=False)
        d = D[(D.subject == a.subject) & (D.number == a.number)].iloc[0]
        print(f"\n{a.subject} {a.number} {d.content}: R^2 before {100 * d.before:.1f}, predicted {100 * d.predicted:.1f}, "
              f"after {100 * d.after:.1f} %; rms {d.rms_mg:.1f} mg -> {out}")


if __name__ == "__main__":
    main()
