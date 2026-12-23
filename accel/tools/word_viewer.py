"""
Word trials side by side, in a window you can step through: the synthetic sensor readings and the five
people's recordings of the same word. One row per sensor (S1-S5); one column for the synthetic, then
one per person.

    python accel/tools/word_viewer.py [--smooth HZ] [--tilt [PERSON]] [--shift shared|own|curve|filter] [--session N] [--trial K] [--band LO HI [--filter-synth]] [--align] [--frac F] [--save PNG]

The synthetic is synth-batch.ts's output for the word (111 Hz like the recordings, gravity in, no noise,
no bias) with the paths smoothed at --smooth Hz before they are differentiated (0: not smoothed; the
default here). It is read from any folder under --synth-root that synth-batch wrote with the same
settings (body, rate 1, that smoothing, 111 Hz), and a word that is in none of them is synthesized on
the spot: synth-batch.ts on that one word (with its list's labelled pronunciation), about 0.6 s, into
<synth-root>/viewer/<body>_smooth<HZ>/. The folders of earlier runs are only read.

--tilt shows the model with the boards' fitted tilt (sensors.ts ARTIC_TILT, accel.md 14.8): only folders
synth-batch made with it are read (results/synth/male_tilt), a word not there is made with it (into
<body>_smooth<HZ>_tilt/), and the smoothing defaults to 12 Hz, the fit's. Without it, only folders made
without it. --tilt PERSON (HHJ, JJH, LJSA, LTG, SMC) shows instead the model with that person's own fit
(gyrofit/fit_tilt12.py's articTilt_<person>.json, accel.md 14.8 사람별 보정): the folders synth-batch made
with it (--tilt-table, results/synth/male_tilt_<person>), a word not there made with it (into
<body>_smooth<HZ>_tilt_<person>/), and that person's column marked. With --tilt, buttons in the window
switch between the shared fit and each person's.

--shift moves the sites as fitted to the recordings too (accel.md 14.8, 병진; implies --tilt): shared scales each
site's own movement per head axis (sensors.ts SHIFT_SCALE, synth-batch --shift-scale 1: results/synth/male_tilt_scale),
own adds the tilt's person's own extra movement (gyrofit/fit_shift12.py's articShift_<person>.json, synth-batch
--shift-table: results/synth/male_tilt_<person>_shift), fitted on top of that person's own tilt, so it needs
--tilt PERSON. curve tilts the boards by the --tilt PERSON's curves of the articulators instead of straight gains
(a one-layer KAN, accel.md 14.8 조음값별 곡선) and moves the sites by the extra movement fitted with them, jointly
(gyrofit/fit_shift_spline.py's articCurve_<person>.json, synth-batch --curve-table: results/synth/male_curve_<person>).
filter adds a straight filter of the articulators in the synthesis's time (+-80 ms) to those curves, with lateral
among the articulators, all fitted together (accel.md 14.8 합성 시간 필터; gyrofit/fit_filter.py's
articFilter_<person>.json: results/synth/male_filter_<person>). A word not in such a folder is made into
<body>_smooth<HZ>_tilt[_<person>]_scale, _shift, _curve or _filter/. The window's 병진 buttons switch between
원래 모델 (the engine's movement), 공용 병진, 개인 병진, 곡선 기울기 and 필터 기울기.

Each axis is shown in mg with its median taken off (gravity out), or filtered (zero phase, the Butterworth
compare.py uses): --band LO HI band-passes, --band 0 HI only low-passes (after the median is taken off).
The recordings only, unless --filter-synth (or the box in the window): the synthetic is drawn at the engine's
own speed, not stretched onto a recording as compare.py does before it filters, so the same filter cuts more of it
(at 0.3-2 Hz the synthetic "come" keeps 40 % of its RMS). x, y, z in red, green, blue. Each column shows its whole signal on its
own clock, from the start of the file. Orange: the synthetic's planned phones (labelled; its title's 음소 is
their length). Grey: the speech spans compare.py uses, the synthetic's (its title's 비교) and each
recording's. A recording's: the RMS envelope of the 15 channels at 0.3-20 Hz over 100 ms, above
floor + --frac x (peak - floor), the floor its 10th percentile; gaps under 0.3 s closed, the most energetic
run kept. The synthetic's: the same envelope of its readings at its own timing (from its .kin.f32 paths, as
compare.py reads them), from the first run above the threshold to the last (extent()); the mouth moves before
the first phone and after the last, so it is longer than the phones (male_lip: 0.51 s against 0.40 s at 0.3).
compare.py stretches the synthetic's span onto the recording's. The threshold is 0.2 by default, as the fits
use since 2026-12-22 (gyrofit/paths.py FRAC, results/compare_lip_f0.2): compare.py's default 0.3, the fits'
before (results/compare_lip), gives a median span of 1.05 s over the 3500 word trials, a quarter under 0.8 s,
for words said in 1-2 s; 0.2 gives 1.6 s.

Gravity alignment (--align, or the box in the window): each recording is turned, sensor by sensor, by the
smallest rotation taking its median gravity direction onto the synthetic sensor's rest direction (the
angle is printed in each panel). compare.py turns the synthetic onto each recording instead; here one
synthetic column faces five boards, each set on the face at its own angle, so the boards are turned onto
the model and all six columns share its axes. It fixes 2 of the 3 rotations (not the turn about gravity).

In the window: previous / next trial (also the left and right arrow keys), the session and trial boxes
(Enter or "go"), "share y per row" (one y range across the six columns of a row), gravity alignment,
with --tilt whose tilt fit the synthetic uses (공용, or a person's own) and its movement (병진: 원래 모델, 공용 병진,
개인 병진, 곡선 기울기: the person's curved tilt with its movement, 필터 기울기: with the filter on top), and the
filter shown (표시: 원신호,
12 Hz low-pass, 0.3-20 Hz as compare.py compares, 0.3-12 Hz, 0.3-2 Hz as the tilt fit; --band's own if
it is none of these), and whether the synthetic is filtered too.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parents[1]
sys.path.insert(0, str(TOOLS))
import compare as C  # noqa: E402  (it sets the Agg backend; main() switches back for the window)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.widgets import Button, CheckButtons, TextBox  # noqa: E402

FS = 111.0  # the recordings' rate, and the synthetic's
AXIS_COLORS = ["#D1495B", "#2E9E5B", "#2F6FD0"]
INK, INK2 = "#1B2430", "#5A6472"
USED = "#E2E6EB"  # compare.py's speech spans
PHONES = ["#FDE3D3", "#FAD2B9"]  # the synthetic's planned phones, alternating (tints of SYNTH_COLOR)
SYNTH_COLOR = "#F47230"
# the window's 표시 buttons: None the median off only, (0, HI) a low-pass, (LO, HI) a band-pass (Hz)
FILTERS = [None, (0.0, 12.0), (0.3, 20.0), (0.3, 12.0), (0.3, 2.0)]


def lowpass(x: np.ndarray, fs: float, hi: float) -> np.ndarray:
    """zero-phase Butterworth low-pass along time: compare.bandpass without its high-pass"""
    sos = butter(2, min(hi, 0.45 * fs), btype="low", fs=fs, output="sos")
    n = int(2 * fs)
    flat = x.reshape(len(x), -1)
    padded = np.concatenate([np.repeat(flat[:1], n, 0), flat, np.repeat(flat[-1:], n, 0)])
    return sosfiltfilt(sos, padded, axis=0)[n:-n].reshape(x.shape)


def filter_name(band: tuple[float, float] | None, short: bool = False) -> str:
    if band is None:
        return "원신호" if short else "축마다 중앙값을 뺀 값 (정지 중력 제외)"
    lo, hi = band
    if lo <= 0:
        return f"{hi:g} Hz 저역" if short else f"{hi:g} Hz 저역통과 (중앙값을 뺀 뒤)"
    return f"{lo:g}–{hi:g} Hz" if short else f"{lo:g}–{hi:g} Hz 대역통과"


def word_lists(data: Path) -> dict[int, dict[int, dict[str, str]]]:
    """session -> trial number -> the list's row (Number, Content, English)"""
    out = {}
    for s in range(1, 100):
        p = data / "word" / f"Word_List_session_{s}.csv"
        if not p.exists():
            break
        df = pd.read_csv(p, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        out[s] = {int(r["Number"]): {k: str(v).strip() for k, v in r.items()} for _, r in df.iterrows()}
    if not out:
        sys.exit(f"no word lists in {data / 'word'}")
    return out


class SynthSource:
    """the synthetic readings of a word at one smoothing, tilt and movement: from a matching synth-batch folder,
    else made now. tilt: "" none, "shared" the boards' fitted ARTIC_TILT, else a person whose own fit (`table`) is
    used. shift: "" the engine's movement, "shared" SHIFT_SCALE's, "own" the tilt's person's (`shift_table`), "curve"
    the tilt's person's curved tilt and the movement fitted with it (`shift_table`: their articCurve_<person>.json),
    "filter" that with a filter in the synthesis's time on top (`shift_table`: their articFilter_<person>.json)"""

    def __init__(self, root: Path, smooth: float, body: str, bun: str, tilt: str = "", table: Path | None = None,
                 shift: str = "", shift_table: Path | None = None):
        self.root, self.smooth, self.body, self.bun, self.tilt, self.table = root, smooth, body, bun, tilt, table
        self.shift, self.shift_table = shift, shift_table
        suffix = {"": "", "shared": "_tilt"}.get(tilt, f"_tilt_{tilt}") + {"": "", "shared": "_scale", "own": "_shift", "curve": "_curve", "filter": "_filter"}[shift]
        self.cache = root / "viewer" / f"{body}_smooth{smooth:g}{suffix}"
        self.folders = [p.parent for p in sorted(root.glob("*/index.json")) + sorted(root.glob("viewer/*/index.json"))
                        if self._matches(p) and p.parent != self.cache]
        self.indexes: dict[Path, dict] = {}

    def _matches(self, index: Path) -> bool:
        try:
            s = json.loads(index.read_text(encoding="utf-8"))["settings"]
        except (OSError, ValueError, KeyError):
            return False
        sp = s.get("sensor", {})
        tilt = float(s.get("coupling", {}).get("articTilt", 0))  # outputs before ARTIC_TILT: none
        # one person's own tilt (synth-batch --tilt-table, male_tilt_<person>) is not the shared model, nor another's
        own = s.get("tiltTable", {}).get("subject") if "tiltTable" in s else None
        # the movement: scaled as SHIFT_SCALE (synth-batch --shift-scale), a person's extra (--shift-table), or neither
        scale = float(s.get("coupling", {}).get("shiftScale", 0))
        moved = (s.get("shiftTable") or {}).get("subject")
        # a person's curved tilt with its movement (--curve-table, male_curve_<person>): no tilt table, no shift table;
        # with a filter in synth time on top (male_filter_<person>) or not
        curve = (s.get("curveTable") or {}).get("subject")
        filtered = "filter" in (s.get("curveTable") or {})
        if self.shift in ("curve", "filter"):
            person = tilt == 1.0 and own is None and curve == self.tilt and filtered == (self.shift == "filter")
        else:
            person = curve is None and own == (None if self.tilt in ("", "shared") else self.tilt)
        return (tilt == (1.0 if self.tilt else 0.0) and person
                and scale == (1.0 if self.shift == "shared" else 0.0) and moved == (self.tilt if self.shift == "own" else None)
                and s.get("body") == self.body and float(s.get("rate", 1)) == 1.0
                and float(s.get("trajectorySmoothingHz", -1)) == self.smooth and float(sp.get("fs", 0)) == FS
                and sp.get("noise") == 0 and sp.get("bias") == 0 and sp.get("gravity") is True)

    def _index(self, folder: Path) -> dict:
        if folder not in self.indexes:
            p = folder / "index.json"
            self.indexes[folder] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"items": {}}
        return self.indexes[folder]

    def where(self, word: str) -> tuple[Path, dict] | None:
        for f in self.folders + [self.cache]:
            it = self._index(f)["items"].get(word)
            if it and (f / it["file"]).exists():
                return f, it
        return None

    def make(self, row: dict[str, str]) -> None:
        """synth-batch.ts on this one word (its list row, so a labelled pronunciation holds)"""
        self.cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            lst = Path(tmp) / "word.csv"
            lst.write_text(f"Number,Content,English\n{row['Number']},{row['Content']},{row.get('English', '')}\n", encoding="utf-8")
            cmd = [self.bun, str(TOOLS / "synth-batch.ts"), "--list", str(lst), "--out", str(self.cache),
                   "--body", self.body, "--fs", f"{FS:g}", "--smooth", f"{self.smooth:g}",
                   "--artic-tilt", "1" if self.tilt else "0"]
            if self.shift in ("curve", "filter"):
                if not (self.shift_table and self.shift_table.exists()):
                    fit = "fit_shift_spline.py" if self.shift == "curve" else "fit_filter.py"
                    raise RuntimeError(f"{self.tilt}'s {self.shift} table {self.shift_table} is missing: run accel/tools/gyrofit/{fit}")
                cmd += ["--curve-table", str(self.shift_table)]
            elif self.tilt not in ("", "shared"):
                if not (self.table and self.table.exists()):
                    raise RuntimeError(f"{self.tilt}'s tilt table {self.table} is missing: run accel/tools/gyrofit/fit_tilt12.py")
                cmd += ["--tilt-table", str(self.table)]
            if self.shift == "shared":
                cmd += ["--shift-scale", "1"]
            elif self.shift == "own":
                if not (self.shift_table and self.shift_table.exists()):
                    raise RuntimeError(f"{self.tilt}'s movement table {self.shift_table} is missing: run accel/tools/gyrofit/fit_shift12.py")
                cmd += ["--shift-table", str(self.shift_table)]
            try:
                r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, encoding="utf-8", errors="replace")
            except FileNotFoundError:
                raise RuntimeError(f"bun not found ({self.bun}); pass --bun <path to bun>")
        self.indexes.pop(self.cache, None)
        if r.returncode:
            raise RuntimeError(f"synth-batch.ts failed:\n{r.stdout[-800:]}\n{r.stderr[-800:]}")

    def get(self, row: dict[str, str], on_make=None):
        """(folder, the index item, time [n], readings [n, 5, 3] in g, phone per sample [n])"""
        word = row["Content"]
        hit = self.where(word)
        if hit is None:
            if on_make:
                on_make(word)
            self.make(row)
            hit = self.where(word)
            if hit is None:
                raise RuntimeError(f"synth-batch.ts wrote no \"{word}\" to {self.cache}")
        f, it = hit
        d = pd.read_csv(f / it["file"], keep_default_na=False)
        cols = [f"{s}_{a}_g" for s in C.SENSORS for a in C.AXES]
        return f, it, d["time_s"].to_numpy(float), d[cols].to_numpy(float).reshape(len(d), 5, 3), d["phone"].astype(str).to_numpy()


def compare_span(folder: Path, word: str, item: dict, frac: float) -> tuple[float, float] | None:
    """the synthetic's span as compare.py finds it (Rates.natural: its readings at its own timing from the
    .kin.f32 paths, 0.3-20 Hz, from the first run above the threshold to the last, extent()), on the CSV's clock
    (it starts at kinT0); None if the folder has no paths for it"""
    syn = C.Synth(str(folder), FS)
    if word not in syn:
        return None
    s0, s1 = C.extent(C.envelope(C.bandpass(syn.natural(word), FS, 0.3, 20.0), FS), FS, frac)
    t0 = float(item.get("kinT0", 0.0))
    return t0 + s0 / FS, t0 + s1 / FS


def runs_of(labels: np.ndarray) -> list[tuple[int, int, str]]:
    """(start, end, label) of each run of one non-empty label"""
    out, i = [], 0
    while i < len(labels):
        j = i
        while j + 1 < len(labels) and labels[j + 1] == labels[i]:
            j += 1
        if labels[i]:
            out.append((i, j + 1, labels[i]))
        i = j + 1
    return out


class Viewer:
    def __init__(self, a, interactive: bool):
        self.a = a
        self.data = Path(a.data)
        self.lists = word_lists(self.data)
        self.order = [(s, k) for s in sorted(self.lists) for k in sorted(self.lists[s])]
        root = self.data / "word"
        self.subjects = sorted(d.name for d in root.iterdir() if (d / "IMU").is_dir())
        if a.tilt not in ("", "shared"):
            who = [p for p in self.subjects if p.lower() == a.tilt.lower()]
            if not who:
                sys.exit(f"--tilt {a.tilt}: no such person (the shared fit: --tilt alone; a person's: {', '.join(self.subjects)})")
            a.tilt = who[0]
        if a.shift in ("own", "curve", "filter") and a.tilt in ("", "shared"):
            sys.exit(f"--shift {a.shift}: a person's own fit: --tilt PERSON ({', '.join(self.subjects)})")
        self.tilt, self.shift, self.srcs = a.tilt, a.shift, {}
        self.src = self._source(a.tilt, a.shift)
        self.share_y, self.align = False, a.align
        self.band = tuple(a.band) if a.band else None
        self.filter_synth = a.filter_synth
        self.pos = self._find(a.session, a.trial)
        if self.pos is None:
            sys.exit(f"no session {a.session} trial {a.trial} (sessions {min(self.lists)}-{max(self.lists)})")

        plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False,
                             "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                             "axes.edgecolor": "#C8CDD3", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                             "axes.grid": True, "grid.color": "#EEF0F2", "grid.linewidth": 0.6})
        ncol = 1 + len(self.subjects)
        self.fig = plt.figure(figsize=(3.1 * ncol + 1.0, 10.6))
        bottom = 0.165 if interactive else 0.06
        gs = self.fig.add_gridspec(5, ncol, left=0.075, right=0.99, top=0.885, bottom=bottom, hspace=0.28, wspace=0.2)
        self.axes = np.array([[self.fig.add_subplot(gs[r, c]) for c in range(ncol)] for r in range(5)])
        self.title = self.fig.text(0.01, 0.985, "", ha="left", va="top", fontsize=13, color=INK, fontweight="bold")
        self.sub = self.fig.text(0.01, 0.948, "", ha="left", va="top", fontsize=9.5, color=INK2)
        self.status = self.fig.text(0.99, 0.012 if interactive else 0.005, "", ha="right", va="bottom", fontsize=9, color=INK2)
        self.fig.legend([Line2D([], [], color=c, lw=1.6) for c in AXIS_COLORS], ["x", "y", "z"],
                        loc="upper right", bbox_to_anchor=(0.99, 0.995), ncol=3, frameon=False, fontsize=10)
        self.names = {}
        if interactive:
            self._controls()

    def _source(self, tilt: str, shift: str) -> SynthSource:
        """the synthetic at this tilt and movement (one each, kept): a person's own fits are fit_tilt12.py's
        articTilt_<person>.json and fit_shift12.py's articShift_<person>.json, the curved tilt fit_shift_spline.py's
        articCurve_<person>.json, with the filter fit_filter.py's articFilter_<person>.json"""
        if (tilt, shift) not in self.srcs:
            fits = Path(self.a.synth_root).parent / "gyrofit"
            table = fits / f"articTilt_{tilt}.json" if tilt not in ("", "shared") else None
            moved = (fits / {"own": f"articShift_{tilt}.json", "curve": f"articCurve_{tilt}.json", "filter": f"articFilter_{tilt}.json"}[shift]
                     if shift in ("own", "curve", "filter") else None)
            self.srcs[tilt, shift] = SynthSource(Path(self.a.synth_root), self.a.smooth, self.a.body, self.a.bun, tilt, table, shift, moved)
        return self.srcs[tilt, shift]

    def _tilt_name(self) -> str:
        return ({"": "", "shared": "기울기 보정 공용"}.get(self.tilt, f"기울기 보정 {self.tilt} 본인")
                + {"": "", "shared": " · 공용 병진", "own": " · 개인 병진", "curve": " · 곡선 기울기 (병진 함께)",
                   "filter": " · 필터 기울기 (곡선 + 합성 시간 필터, 병진 함께)"}[self.shift])

    # ------------------------------------------------------------------ navigation

    def _find(self, session: int, trial: int) -> int | None:
        try:
            return self.order.index((session, trial))
        except ValueError:
            return None

    def step(self, d: int) -> None:
        self.pos = (self.pos + d) % len(self.order)
        self.draw()

    def go(self, _=None) -> None:
        try:
            s, k = int(self.box_s.text.strip()), int(self.box_t.text.strip())
        except ValueError:
            self._say("세션과 trial에 숫자를 넣으세요", "#C0392B")
            return
        p = self._find(s, k)
        if p is None:
            n = sorted(self.lists.get(s, {}))
            rng = f"trial {n[0]}–{n[-1]}" if n else f"세션 {min(self.lists)}–{max(self.lists)}"
            self._say(f"세션 {s} trial {k} 없음 ({rng})", "#C0392B")
            return
        self.pos = p
        self.draw()

    def _controls(self) -> None:
        f = self.fig
        self.b_prev = Button(f.add_axes([0.075, 0.025, 0.07, 0.045]), "◀ 이전", color="#F3F4F6", hovercolor="#E2E6EA")
        self.b_next = Button(f.add_axes([0.15, 0.025, 0.07, 0.045]), "다음 ▶", color="#F3F4F6", hovercolor="#E2E6EA")
        self.box_s = TextBox(f.add_axes([0.285, 0.025, 0.045, 0.045]), "세션 ", initial="")
        self.box_t = TextBox(f.add_axes([0.385, 0.025, 0.05, 0.045]), "trial ", initial="")
        self.b_go = Button(f.add_axes([0.445, 0.025, 0.05, 0.045]), "이동", color="#FDE6DA", hovercolor="#FBD3BE")
        self.checks = CheckButtons(f.add_axes([0.53, 0.012, 0.2, 0.07], frameon=False),
                                   ["행마다 y축 공유", "중력 정렬 (실측을 모델 축으로)"], [self.share_y, self.align])
        self.b_tilt = {}
        if self.tilt:  # whose tilt fit the synthetic uses: the shared one, or a person's own
            f.text(0.742, 0.0475, "기울기", ha="left", va="center", fontsize=9.5, color=INK)
            for j, t in enumerate(["shared", *self.subjects]):
                b = Button(f.add_axes([0.775 + 0.0361 * j, 0.025, 0.0331, 0.045]), "공용" if t == "shared" else t,
                           color="#F3F4F6", hovercolor="#E2E6EA")
                b.on_clicked(lambda _, t=t: self.set_tilt(t))
                self.b_tilt[t] = b
            self._mark(self.b_tilt, self.tilt)
            # the sites' movement, a row above: the engine's, scaled as fitted for all, or the tilt's person's own
            f.text(0.742, 0.0985, "병진", ha="left", va="center", fontsize=9.5, color=INK)
            self.b_shift = {}
            for j, (sh, name) in enumerate((("", "원래 모델"), ("shared", "공용 병진"), ("own", "개인 병진"), ("curve", "곡선 기울기"),
                                            ("filter", "필터 기울기"))):
                b = Button(f.add_axes([0.775 + 0.0433 * j, 0.079, 0.0413, 0.039]), name, color="#F3F4F6", hovercolor="#E2E6EA")
                b.on_clicked(lambda _, sh=sh: self.set_shift(sh))
                self.b_shift[sh] = b
            self._mark(self.b_shift, self.shift)
        # the filter shown, a row above: the presets, and --band's own if it is none of them
        bands = FILTERS if self.band in FILTERS else [FILTERS[0], self.band, *FILTERS[1:]]
        f.text(0.075, 0.0985, "표시", ha="left", va="center", fontsize=9.5, color=INK)
        self.b_band = {}
        for j, band in enumerate(bands):
            b = Button(f.add_axes([0.105 + 0.075 * j, 0.079, 0.07, 0.039]), filter_name(band, short=True),
                       color="#F3F4F6", hovercolor="#E2E6EA")
            b.on_clicked(lambda _, band=band: self.set_band(band))
            self.b_band[band] = b
        self._mark(self.b_band, self.band)
        self.syn_box = CheckButtons(f.add_axes([0.115 + 0.075 * len(bands), 0.072, 0.11, 0.053], frameon=False),
                                    ["합성에도 적용"], [self.filter_synth])
        self.syn_box.on_clicked(self._filter_synth)
        self.b_prev.on_clicked(lambda _: self.step(-1))
        self.b_next.on_clicked(lambda _: self.step(1))
        self.b_go.on_clicked(self.go)
        self.box_s.on_submit(self.go)
        self.box_t.on_submit(self.go)
        self.checks.on_clicked(self._toggle)
        f.canvas.mpl_connect("key_press_event", self._key)

    def set_tilt(self, tilt: str) -> None:
        """the synthetic with another tilt fit (the same trial)"""
        if tilt == self.tilt:
            return
        if tilt == "shared" and self.shift in ("own", "curve", "filter"):  # a person's own movement goes with their own tilt
            self.shift = ""
            self._mark(self.b_shift, self.shift)
        self.tilt, self.src = tilt, self._source(tilt, self.shift)
        self._mark(self.b_tilt, self.tilt)
        self.draw()

    def set_shift(self, shift: str) -> None:
        """the synthetic with another movement of the sites (the same trial and tilt)"""
        if shift == self.shift:
            return
        if shift in ("own", "curve", "filter") and self.tilt in ("", "shared"):
            self._say(("개인 병진은 그 사람의 기울기 위에 맞춘 값입니다" if shift == "own"
                       else ("곡선" if shift == "curve" else "필터") + " 기울기는 사람마다 맞춘 값입니다")
                      + ": 기울기에서 사람을 먼저 고르세요", "#C0392B")
            return
        self.shift, self.src = shift, self._source(self.tilt, shift)
        self._mark(self.b_shift, self.shift)
        self.draw()

    def set_band(self, band: tuple[float, float] | None) -> None:
        """show the same trial through another filter"""
        if band == self.band:
            return
        self.band = band
        self._mark(self.b_band, self.band)
        self._render()

    def _filter_synth(self, _label: str) -> None:
        self.filter_synth = self.syn_box.get_status()[0]
        if self.band:
            self._render()

    @staticmethod
    def _mark(buttons: dict, on) -> None:
        for k, b in buttons.items():  # the shown one's button in the accent
            b.color = "#FDE6DA" if k == on else "#F3F4F6"
            b.ax.set_facecolor(b.color)
            b.label.set_fontweight("bold" if k == on else "normal")

    def _toggle(self, label: str) -> None:
        share_y, align = self.checks.get_status()
        self.share_y = share_y
        if align != self.align:
            self.align = align
            self._render()
            return
        self._limits()
        self.fig.canvas.draw_idle()

    def _key(self, ev) -> None:
        if any(b.capturekeystrokes for b in (self.box_s, self.box_t)):
            return
        if ev.key == "left":
            self.step(-1)
        elif ev.key == "right":
            self.step(1)

    def _say(self, msg: str, color: str = INK2, now: bool = False) -> None:
        self.status.set_text(msg)
        self.status.set_color(color)
        if now:
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
        else:
            self.fig.canvas.draw_idle()

    # ------------------------------------------------------------------ drawing

    def _shown(self, x: np.ndarray, synth: bool = False) -> np.ndarray:
        """[n, 5, 3] in mg: the median off, then low-passed if the filter is (0, HI); or band-passed. The synthetic
        only with filter_synth"""
        band = self.band if (self.filter_synth or not synth) else None
        if band and band[0] > 0:
            return 1000 * C.bandpass(x, FS, *band)
        x = x - np.median(x, axis=0)
        return 1000 * (lowpass(x, FS, band[1]) if band else x)

    def draw(self) -> None:
        """load the trial (the synthetic, made if need be, and each person's recording), then render it"""
        s, k = self.order[self.pos]
        row = self.lists[s][k]
        word = row["Content"]
        if hasattr(self, "box_s"):
            for box, val in ((self.box_s, s), (self.box_t, k)):
                box.eventson = False  # set_val would submit, and so draw again
                box.set_val(str(val))
                box.eventson = True
        self._say("")
        cols = []  # per column: (title, t from the file's start, readings [n, 5, 3] in g, spans [(t0, t1, label)])
        try:
            tilt = f", {self._tilt_name()}" if self.tilt else ""
            f, it, ts, x, phones = self.src.get(row, lambda w: self._say(f"\"{w}\" 합성 중 (평활 {self.a.smooth:g} Hz{tilt})…", now=True))
            self._say("")
            spans = [(ts[i0], ts[min(i1, len(ts) - 1)], p) for i0, i1, p in runs_of(phones)]
            used = compare_span(f, row["Content"], it, self.a.frac)
            if used:
                spans.append((*used, None))
            name = f"합성 ({self._tilt_name()})" if self.tilt else "합성"
            cmp = f" · 비교 {used[1] - used[0]:.2f} s" if used else ""
            cols.append((f"{name} · 음소 {it['speechEnd'] - it['speechStart']:.2f} s{cmp}", ts, x, spans))
            where = Path(os.path.relpath(f, self.a.synth_root)).as_posix()
            transcription = it["transcription"]
        except RuntimeError as e:
            print(e, file=sys.stderr)
            self._say(f"합성 실패: {str(e).splitlines()[0]}", "#C0392B")
            cols.append(("합성 실패", None, None, []))
            where, transcription = "?", "?"
        for subj in self.subjects:
            p = self.data / "word" / subj / "IMU" / f"session_{s}" / f"word{k}.mat"
            if not p.exists():
                cols.append((f"{subj} · 파일 없음", None, None, []))
                continue
            x = C.load_measured(str(p))
            env = C.envelope(C.bandpass(x, FS, 0.3, 20.0), FS)
            m0, m1, _, _ = C.span(env, FS, self.a.frac, 0.3)
            mark = " · 이 사람 계수" if subj == self.tilt else ""
            cols.append((f"{subj} · 발화 {(m1 - m0) / FS:.2f} s{mark}", np.arange(len(x)) / FS, x, [(m0 / FS, m1 / FS, None)]))
        self.loaded = cols
        self.title.set_text(f"세션 {s} · trial {k}   \"{word}\"   /{transcription}/")
        self.where = where
        print(f"session {s} trial {k}: {word} /{transcription}/  synth {where}"
              + {"": "", "shared": " (shared tilt"}.get(self.tilt, f" ({self.tilt}'s own tilt")
              + {"": "", "shared": ", shared movement scale", "own": f", {self.tilt}'s own movement",
                    "curve": f", {self.tilt}'s curved tilt with its movement",
                    "filter": f", {self.tilt}'s curved tilt and filter with their movement"}[self.shift] + (")" if self.tilt else ""))
        self._render()

    def _aligned(self) -> tuple[list, list]:
        """per column: the readings to show (g) and, for a recording turned, each sensor's turn (deg). Turned:
        each recording, per sensor, by the smallest rotation taking its median gravity direction onto the
        synthetic sensor's (compare.py's alignment, the other way round: one synthetic, five boards)"""
        syn = self.loaded[0][2]
        gs = C.gravity_dirs(syn) if syn is not None else None
        out, turns = [], []
        for ci, (_, _, x, _) in enumerate(self.loaded):
            if x is None or ci == 0 or not self.align or gs is None:
                out.append(x)
                turns.append(None)
                continue
            gm = C.gravity_dirs(x)
            out.append(np.stack([x[:, i] @ C.rot_between(gm[i], gs[i]).T for i in range(5)], axis=1))
            turns.append(np.degrees(np.arccos(np.clip((gm * gs).sum(axis=1), -1.0, 1.0))))
        return out, turns

    def _render(self) -> None:
        xs, turns = self._aligned()
        self.cols = [(title, t, None if x is None else self._shown(x, synth=ci == 0), spans)
                     for ci, ((title, t, _, spans), x) in enumerate(zip(self.loaded, xs))]
        sites = self._sites()
        self.phone_labels = []
        for r in range(5):
            for ci, (title, t, y, spans) in enumerate(self.cols):
                ax = self.axes[r, ci]
                ax.clear()
                ax.tick_params(labelsize=7.5, length=2)
                if t is None:
                    ax.text(0.5, 0.5, "없음", transform=ax.transAxes, ha="center", va="center", color=INK2)
                else:
                    for i, (a0, a1, lab) in enumerate(spans):
                        if lab is None:  # compare.py's span, grey, under the synthetic's phones
                            ax.axvspan(a0, a1, color=USED, lw=0, zorder=0)
                            continue
                        ax.axvspan(a0, a1, color=PHONES[i % 2], lw=0, zorder=0.5)
                        if lab and r == 0:
                            self.phone_labels.append(ax.text((a0 + a1) / 2, 1.0, lab, transform=ax.get_xaxis_transform(),
                                                             ha="center", va="bottom", fontsize=9, color=INK))
                    for j in range(3):
                        ax.plot(t, y[:, r, j], color=AXIS_COLORS[j], lw=1.0)
                    if turns[ci] is not None:
                        ax.text(0.01, 0.98, f"회전 {turns[ci][r]:.0f}°", transform=ax.transAxes, ha="left", va="top",
                                fontsize=7.5, color=INK2)
                if r == 0:  # the synthetic's title in its colour; the person whose own tilt it has, in bold
                    own = ci > 0 and self.subjects[ci - 1] == self.tilt
                    ax.set_title(title, fontsize=10, color=SYNTH_COLOR if ci == 0 else INK, pad=14 if ci == 0 else 6,
                                 fontweight="bold" if ci == 0 or own else "normal")
                if ci == 0:
                    ax.set_ylabel(f"{C.SENSORS[r]}  {sites[r]}\n(mg)", fontsize=8.5, color=INK)
                if r == 4:
                    ax.set_xlabel("시간 (s)", fontsize=8)
                else:
                    ax.tick_params(labelbottom=False)
        self._limits()

        smooth = f"평활 {self.a.smooth:g} Hz" if self.a.smooth > 0 else "평활 없음"
        shown = filter_name(self.band)
        if self.band:
            shown += ", 합성에도" if self.filter_synth else ", 실측만 (합성은 중앙값만 뺌)"
        align = " · 중력 정렬: 실측을 센서마다 모델의 정지 중력 방향으로 회전" if self.align else ""
        self.sub.set_text(f"합성: {smooth} ({self.where}), 111 Hz, 잡음 없음 · 표시: {shown}{align} · "
                          f"회색: compare.py가 쓰는 발화 구간 (임계값 {self.a.frac:g}) · 주황: 합성의 계획된 음소")
        self.fig.canvas.draw_idle()

    def _sites(self) -> list[str]:
        if not self.names:
            hit = next((self.src._index(f) for f in self.src.folders + [self.src.cache] if self.src._index(f).get("settings")), None)
            sites = {x["id"]: x.get("name", "") for x in (hit or {}).get("settings", {}).get("sites", [])}
            self.names = {i: sites.get(s, "") for i, s in enumerate(C.SENSORS)}
        return [self.names[i] for i in range(5)]

    def _limits(self) -> None:
        """x: each column's whole signal; y: each panel, or one range per row"""
        live = [(ci, c[1]) for ci, c in enumerate(self.cols) if c[1] is not None]
        for ci, t in live:
            for r in range(5):
                self.axes[r, ci].set_xlim(t[0], t[-1])
        # the phones' labels, where they fit
        if self.phone_labels:
            lo, hi = self.axes[0, 0].get_xlim()
            xs = sorted((tx.get_position()[0] - lo) / (hi - lo) for tx in self.phone_labels)
            fit = all(b - a > 0.05 for a, b in zip(xs, xs[1:]))
            for tx in self.phone_labels:
                tx.set_visible(fit)
        for r in range(5):
            lims = [(float(self.cols[ci][2][:, r].min()), float(self.cols[ci][2][:, r].max())) for ci, _ in live]
            for (ci, _), (lo, hi) in zip(live, lims):
                if self.share_y:
                    lo, hi = min(l for l, _ in lims), max(h for _, h in lims)
                pad = 0.06 * max(hi - lo, 1.0)
                self.axes[r, ci].set_ylim(lo - pad, hi + pad)


def main() -> None:
    ws = REPO.parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smooth", type=float, help="the synthetic paths' smoothing (Hz; 0: none, synth-batch's default is 12). Default 0, 12 with --tilt")
    p.add_argument("--tilt", nargs="?", const="shared", default="", metavar="PERSON",
                   help="the model with the boards' fitted tilt (ARTIC_TILT, accel.md 14.8): results/synth/male_tilt; "
                        "--tilt PERSON: that person's own fit (results/synth/male_tilt_<PERSON>). The window switches between them")
    p.add_argument("--shift", choices=["shared", "own", "curve", "filter"], default="",
                   help="the sites' movement as fitted (accel.md 14.8; implies --tilt): shared, each site's own movement scaled "
                        "per head axis (SHIFT_SCALE); own, the --tilt PERSON's own extra movement; curve, the --tilt PERSON's "
                        "curved tilt with the movement fitted with it (results/synth/male_curve_<PERSON>); filter, those curves with "
                        "a filter in the synthesis's time on top (results/synth/male_filter_<PERSON>). The window's 병진 buttons switch")
    p.add_argument("--session", type=int, default=1)
    p.add_argument("--trial", type=int, default=1, help="the trial (the list's Number, the recording's word<k>.mat)")
    p.add_argument("--band", nargs=2, type=float, metavar=("LO", "HI"),
                   help="filter the recordings (Hz) instead of only taking the median off: LO HI band-pass, 0 HI low-pass "
                        "(the window's 표시 buttons switch the filter)")
    p.add_argument("--filter-synth", action="store_true",
                   help="filter the synthetic too (at the engine's speed, so it cuts more than compare.py's filter does)")
    p.add_argument("--align", action="store_true", help="start with gravity alignment on (each recording turned onto the model's axes)")
    p.add_argument("--frac", type=float, default=0.2,
                   help="the recordings' shaded speech span: compare.py's threshold, between the trial's floor (0) and peak (1). "
                        "Default 0.2, as the fits (median span 1.6 s over the 3500 word trials); compare.py's default and the fits before: 0.3 (1.05 s)")
    p.add_argument("--data", default=str(ws / "data" / "hybrid_accel_5ch_emg_6ch"), help="the recordings' folder (word/ in it)")
    p.add_argument("--synth-root", default=str(ws / "results" / "synth"), help="where synth-batch.ts's folders are")
    p.add_argument("--body", default="male", choices=["male", "female", "child"])
    p.add_argument("--bun", default="bun", help="bun, to synthesize a word no folder has")
    p.add_argument("--save", metavar="PNG", help="draw --session/--trial to this file instead of opening a window")
    p.add_argument("--backend", default="TkAgg", help="matplotlib's window backend")
    a = p.parse_args()
    if a.shift and not a.tilt:
        a.tilt = "shared"
    if a.smooth is None:
        a.smooth = 12.0 if a.tilt else 0.0
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    if not (Path(a.data) / "word").is_dir():
        sys.exit(f"no recordings in {a.data} (--data)")
    if a.smooth < 0:
        sys.exit("--smooth: 0 or more")
    if a.band and not 0 <= a.band[0] < a.band[1]:
        sys.exit("--band LO HI: 0 <= LO < HI (LO 0: a low-pass)")
    if not a.save:
        plt.switch_backend(a.backend)
    v = Viewer(a, interactive=not a.save)
    rel = lambda f: Path(os.path.relpath(f, a.synth_root)).as_posix()  # noqa: E731
    tilt = ({"": "", "shared": " with the fitted tilt"}.get(a.tilt, f" with {a.tilt}'s own fitted tilt")
            + {"": "", "shared": " and movement scale", "own": " and own movement", "curve": ", curved, with its movement",
                  "filter": ", curved and filtered, with its movement"}[a.shift])
    print(f"synthetic{tilt} at smoothing {a.smooth:g} Hz from: " + (", ".join(rel(f) for f in v.src.folders) or "none yet")
          + f"; words not there are made in {rel(v.src.cache)}")
    v.draw()
    if a.save:
        v.fig.savefig(a.save, dpi=110)
        print(f"wrote {a.save}")
    else:
        win = getattr(plt.get_current_fig_manager(), "window", None)
        try:
            win.state("zoomed")  # Tk on Windows: the whole screen, so the buttons are on it
        except Exception:
            try:
                win.showMaximized()  # Qt
            except Exception:
                pass
        plt.show()


if __name__ == "__main__":
    main()
