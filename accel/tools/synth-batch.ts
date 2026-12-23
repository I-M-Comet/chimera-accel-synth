/**
 * Synthetic accelerometer readings for lists of words or sentences, to set against recordings
 * (accel/tools/compare.py). Each list is a CSV with `Number,Content,…` rows (the recordings' label
 * files); each distinct Content is said once, through the same pipeline as the /accel/ page.
 *
 *   bun accel/tools/synth-batch.ts --list <csv> [--list <csv> …] --out <dir>
 *       [--body male|female|child] [--fs 111] [--rate 1] [--slow-ramps] [--smooth 12] [--artic-tilt 1] [--tilt-table <json>] [--shift-scale 0] [--shift-table <json>] [--curve-table <json>] [--force]
 *
 * --slow-ramps, with --rate < 1: the movements between phones slowed by the rate too (synth.ts slowRamps:
 * the gestures' ramps and release holds × 1/rate; the engine lengthens only the phones). settings.slowRamps
 * records it.
 *
 * --artic-tilt scales the boards' fitted tilt with the 12 articulators (sensors.ts ARTIC_TILT,
 * `coupling.articTilt`; 0: the model without it). index.json's settings.coupling records it.
 * --tilt-table replaces ARTIC_TILT with another table of the same form, e.g. one participant's own
 * fit (<results>/gyrofit/articTilt_<person>.json, fit_tilt12.py); settings.tiltTable records its
 * file, its subject and its gains (absent: ARTIC_TILT).
 * --shift-scale scales each site's own movement per head axis as fitted (sensors.ts SHIFT_SCALE,
 * `coupling.shiftScale`; 0, the default: as the engine moves it, 1: as fitted). --shift-table adds one
 * participant's fitted extra movement (<results>/gyrofit/articShift_<person>.json, fit_shift12.py; fitted on
 * top of their own tilt, so with --tilt-table articTilt_<person>.json); settings.shiftTable records it.
 * --curve-table tilts the boards by one participant's curves of the articulators instead (sensors.ts
 * `SensorRig.tiltCurve`) and moves the sites by the extra movement fitted with them, jointly
 * (<results>/gyrofit/articCurve_<person>.json, gyrofit/fit_shift_spline.py): not with --tilt-table or
 * --shift-table. A table with a filter (articFilter_<person>.json, gyrofit/fit_filter.py) adds its
 * straight filter in the synthesis's time (`SensorRig.tiltFilter`), and one may read more articulators
 * than the 12 (its articulators); settings.curveTable records its file, subject, articulators, knots,
 * scales, tilt, filter and shift.
 *
 * A list's `English` column, where it has ARPAbet phones ("ae n d"), says how a word was said: the
 * dictionary's entry for the word is replaced by those phones (its stress pattern kept where the
 * vowels line up, else the first vowel stressed), so "and" on its own is /ænd/ as labelled, not the
 * dictionary's weak /ənd/. A word on its own is said in its citation form.
 *
 * Writes <out>/<slug>.csv per item (time_s, phone, S1_x_g … REF_z_g: gravity in, no noise, no bias,
 * the sensor's own low-pass at 0.45 fs), <out>/<slug>.kin.f32 per item (the sites' paths before
 * they are differentiated, for re-timing: float32 little-endian, frames at 250 Hz × 6 sites × x, y,
 * z in metres (head frame, head still), the site's turn about the head's lateral axis, its twist
 * about its own rest X axis and its roll about the head's forward axis, in radians; low-passed as
 * the readings are) and <out>/index.json (Content → files, transcription,
 * the planned speech's start and end, the settings). Items already written are kept (--force:
 * redo them).
 */
import { readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { initChimera } from "../../src/wasm/chimera.ts";
import type { ArticKey } from "../../src/wasm/types.ts";

const root = fileURLToPath(new URL("../../", import.meta.url));

function args(): { lists: string[]; out: string; body: string; fs: number; rate: number; slowRamps: boolean; smooth: number; articTilt: number; tiltTable: string; shiftScale: number; shiftTable: string; curveTable: string; force: boolean } {
  const a = process.argv.slice(2);
  const o = { lists: [] as string[], out: "", body: "male", fs: 111, rate: 1, slowRamps: false, smooth: 12, articTilt: 1, tiltTable: "", shiftScale: 0, shiftTable: "", curveTable: "", force: false };
  for (let i = 0; i < a.length; i++) {
    const v = a[i + 1];
    switch (a[i]) {
      case "--list": o.lists.push(v); i++; break;
      case "--out": o.out = v; i++; break;
      case "--body": o.body = v; i++; break;
      case "--fs": o.fs = Number(v); i++; break;
      case "--rate": o.rate = Number(v); i++; break;
      case "--slow-ramps": o.slowRamps = true; break;
      case "--smooth": o.smooth = Number(v); i++; break;
      case "--artic-tilt": o.articTilt = Number(v); i++; break;
      case "--tilt-table": o.tiltTable = v; i++; break;
      case "--shift-scale": o.shiftScale = Number(v); i++; break;
      case "--shift-table": o.shiftTable = v; i++; break;
      case "--curve-table": o.curveTable = v; i++; break;
      case "--force": o.force = true; break;
      default: throw new Error(`unknown argument ${a[i]}`);
    }
  }
  if (!o.lists.length || !o.out) throw new Error("usage: --list <csv> [--list …] --out <dir> [--body male] [--fs 111] [--rate 1] [--slow-ramps] [--smooth 12] [--artic-tilt 1] [--tilt-table <json>] [--shift-scale 0] [--shift-table <json>] [--curve-table <json>] [--force]");
  return o;
}

/** a label CSV's rows: Content, and its ARPAbet phones where the English column has them (UTF-8, maybe a BOM; no quoted commas in these files) */
function rows(path: string): { text: string; phones: string | null }[] {
  const lines = readFileSync(path, "utf8").replace(/^﻿/, "").split(/\r?\n/).filter((l) => l.trim());
  const head = lines[0].split(",");
  const c = head.indexOf("Content"), e = head.indexOf("English");
  if (c < 0) throw new Error(`${path}: no Content column`);
  return lines
    .slice(1)
    .map((l) => l.split(","))
    .map((f) => ({ text: f[c].trim(), phones: e >= 0 && /^[a-z ]+$/i.test((f[e] ?? "").trim()) ? f[e].trim() : null }))
    .filter((r) => r.text);
}

const VOWELS = new Set(["AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"]);

/** CMUdict's text with the labelled words' entries replaced by their labelled phones */
function withLabels(dict: string, labelled: Map<string, string>): { text: string; changed: string[] } {
  const lines = dict.split("\n");
  const at = new Map<string, number>();
  lines.forEach((l, i) => {
    const w = l.slice(0, l.indexOf("\t"));
    if (w && !at.has(w)) at.set(w, i);
  });
  const changed: string[] = [];
  for (const [word, phones] of labelled) {
    const w = word.toLowerCase();
    const ph = phones.toUpperCase().split(/\s+/);
    const i = at.get(w);
    const old = i === undefined ? [] : lines[i].slice(lines[i].indexOf("\t") + 1).trim().split(/\s+/);
    const stresses = old.filter((p) => /\d$/.test(p)).map((p) => p.slice(-1));
    const nv = ph.filter((p) => VOWELS.has(p)).length;
    let pattern = stresses.length === nv ? stresses : Array.from({ length: nv }, (_, k) => (k === 0 ? "1" : "0"));
    // said on its own, a word has a stressed vowel ("and" is AH0 N D in the dictionary)
    if (!pattern.includes("1")) pattern = pattern.map((s, k) => (k === 0 ? "1" : s));
    let v = 0;
    const entry = ph.map((p) => (VOWELS.has(p) ? p + pattern[v++] : p)).join(" ");
    if (old.join(" ") !== entry) changed.push(`${w}: ${old.join(" ") || "(none)"} → ${entry}`);
    if (i === undefined) lines.push(`${w}\t${entry}`);
    else lines[i] = `${w}\t${entry}`;
  }
  return { text: lines.join("\n"), changed };
}

const slug = (s: string) => s.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "").slice(0, 60) || "item";

const o = args();
const bytes = readFileSync(join(root, "src/wasm/chimera.wasm"));
await initChimera(bytes);
const wasm = new WebAssembly.Module(bytes);
// these read the engine's tables when imported
const E = await import("../../src/wasm/engine.ts");
const A = await import("../../src/ui/analysis.ts");
const H = await import("../../src/ui/render/anatomy3d.ts");
const S = await import("../src/sensors.ts");
const Y = await import("../src/synth.ts");
const X = await import("../src/export.ts");

const BODIES: Record<string, { female: number; child: number }> = { male: { female: 0, child: 0 }, female: { female: 1, child: 0 }, child: { female: 0, child: 1 } };
const F0: Record<string, number> = { male: 112, female: 205, child: 250 };
const body = BODIES[o.body];
if (!body) throw new Error(`--body: one of ${Object.keys(BODIES).join(", ")}`);

const items = o.lists.flatMap(rows);
const labelled = new Map(items.filter((r) => r.phones && !/\s/.test(r.text)).map((r) => [r.text, r.phones!] as [string, string]));
const dict = withLabels(gunzipSync(readFileSync(join(root, "public/data/cmudict.txt.gz"))).toString(), labelled);
const g2p = new E.EnglishG2P();
g2p.setDictionaryText(dict.text);
if (dict.changed.length) console.log(`${dict.changed.length} words said as labelled, not as the dictionary has them:\n  ${dict.changed.join("\n  ")}`);
const model = new A.VoiceModel(body, Y.ENGINE_FS);
const head = new H.Anatomy3D();
const rig = new S.SensorRig(model, head);
rig.coupling.articTilt = o.articTilt;
const tiltTable = o.tiltTable ? JSON.parse(readFileSync(resolve(o.tiltTable), "utf8")) : null;
if (tiltTable) {
  for (const id of ["S1", "S2", "S3", "S4", "S5"])
    for (const ax of ["x", "z"])
      for (const k of S.TILT_ARTICS)
        if (typeof tiltTable.sensors?.[id]?.[ax]?.[k] !== "number") throw new Error(`--tilt-table: no ${id} ${ax} ${k}`);
  rig.tiltTable = tiltTable.sensors;
}
rig.coupling.shiftScale = o.shiftScale;
const shiftTable = o.shiftTable ? JSON.parse(readFileSync(resolve(o.shiftTable), "utf8")) : null;
if (shiftTable) {
  for (const id of ["S1", "S2", "S3", "S4", "S5"])
    for (const ax of ["x", "y", "z"])
      for (const k of S.TILT_ARTICS)
        if (typeof shiftTable.sensors?.[id]?.[ax]?.[k] !== "number") throw new Error(`--shift-table: no ${id} ${ax} ${k}`);
  rig.shiftTable = shiftTable.sensors;
}
const curveTable = o.curveTable ? JSON.parse(readFileSync(resolve(o.curveTable), "utf8")) : null;
if (curveTable) {
  if (tiltTable || shiftTable) throw new Error("--curve-table: its own tilt and movement, not with --tilt-table or --shift-table");
  const arts: string[] = curveTable.articulators ?? [...S.TILT_ARTICS];
  for (const k of S.TILT_ARTICS) if (!arts.includes(k)) throw new Error(`--curve-table: no ${k} among its articulators`);
  for (const k of arts) if (!(E.ARTIC_KEYS as readonly string[]).includes(k)) throw new Error(`--curve-table: ${k} is not an articulator`);
  const ft = curveTable.filter;
  if (ft && !(Array.isArray(ft.lagsMs) && ft.lagsMs.length && ft.lagsMs.every(Number.isFinite))) throw new Error("--curve-table: the filter's lagsMs");
  for (const k of arts) {
    const nk = curveTable.knots?.[k]?.length, nt = curveTable.scales?.[k]?.length;
    if (typeof nk !== "number" || nt !== Math.max(0, nk - 2)) throw new Error(`--curve-table: knots and scales of ${k}`);
    for (const id of ["S1", "S2", "S3", "S4", "S5"]) {
      for (const ax of ["x", "z"]) {
        const c = curveTable.tilt?.[id]?.[ax]?.[k];
        if (!Array.isArray(c) || c.length !== 1 + nt || !c.every(Number.isFinite)) throw new Error(`--curve-table: no tilt ${id} ${ax} ${k}`);
      }
      for (const ax of ["x", "y", "z"])
        if (typeof curveTable.shift?.[id]?.[ax]?.[k] !== "number") throw new Error(`--curve-table: no shift ${id} ${ax} ${k}`);
      if (ft)
        for (const ax of ["x", "z"]) {
          const w = ft.tilt?.[id]?.[ax]?.[k];
          if (!Array.isArray(w) || w.length !== ft.lagsMs.length || !w.every(Number.isFinite)) throw new Error(`--curve-table: no filter ${id} ${ax} ${k}`);
        }
    }
  }
  rig.tiltCurve = { articulators: arts as ArticKey[], knots: curveTable.knots, scales: curveTable.scales, sensors: curveTable.tilt };
  rig.tiltFilter = ft ? { lagsMs: ft.lagsMs, sensors: ft.tilt } : null;
  rig.shiftTable = curveTable.shift;
}
const pv = head.pivot(model);
const spec = { ...S.DEFAULT_SPEC, fs: o.fs, cutoff: 0.45 * o.fs, noise: 0, bias: 0, gravity: true };

const out = resolve(o.out);
mkdirSync(out, { recursive: true });
const indexPath = join(out, "index.json");
type Item = { file: string; kinFile: string; kinFs: number; kinFrames: number; kinT0: number; transcription: string; speechStart: number; speechEnd: number; duration: number };
/** the paths' rate: the engine's control rate (750 Hz) / 3 */
const KIN_DECIMATE = 3;
const index: { settings: object; items: Record<string, Item> } = existsSync(indexPath) && !o.force ? JSON.parse(readFileSync(indexPath, "utf8")) : { settings: {}, items: {} };
index.settings = {
  body: o.body,
  f0: F0[o.body],
  rate: o.rate,
  ...(o.slowRamps ? { slowRamps: true } : {}),
  trajectorySmoothingHz: o.smooth,
  sensor: spec,
  coupling: rig.coupling,
  ...(tiltTable ? { tiltTable: { file: resolve(o.tiltTable), subject: tiltTable.subject ?? null, sensors: tiltTable.sensors } } : {}),
  ...(o.shiftScale ? { shiftScale: S.SHIFT_SCALE } : {}),
  ...(shiftTable ? { shiftTable: { file: resolve(o.shiftTable), subject: shiftTable.subject ?? null, sensors: shiftTable.sensors } } : {}),
  ...(curveTable
    ? {
        curveTable: {
          file: resolve(o.curveTable),
          subject: curveTable.subject ?? null,
          articulators: curveTable.articulators ?? S.TILT_ARTICS,
          knots: curveTable.knots,
          scales: curveTable.scales,
          tilt: curveTable.tilt,
          ...(curveTable.filter ? { filter: curveTable.filter } : {}),
          shift: curveTable.shift,
        },
      }
    : {}),
  labelledPronunciations: dict.changed,
  columns: "time_s, phone, then <site>_<axis>_g for S1…S5 and REF, each axis x, y, z",
  kinematics: "<slug>.kin.f32: float32 LE, frames × sites (S1…S5, REF) × [x, y, z (m, head frame), turn (rad, about the head's lateral axis z), twist (rad, about the site's rest X axis), roll (rad, about the head's forward axis x)]; a sensor's axes at a frame are its rest axes twisted about their X, then turned about z, then rolled about x",
  kinFields: 6,
  axes: "Z out of the skin, Y along the skin towards the board's connector (the participant's left), X = Y × Z (down along the skin on the face)",
  sites: rig.sites.map((s) => ({ id: s.id, name: s.name, restCm: s.rest, axisX: s.axes[0], axisY: s.axes[1], axisZ: s.axes[2] })),
};

const all = [...new Set(items.map((r) => r.text))];
const used = new Set(Object.values(index.items).map((it) => it.file));
let done = 0;
const t0 = performance.now();
for (const text of all) {
  done++;
  if (index.items[text] && existsSync(join(out, index.items[text].file)) && existsSync(join(out, index.items[text].kinFile ?? "-"))) continue;
  let file = `${slug(text)}.csv`;
  for (let k = 2; used.has(file); k++) file = `${slug(text)}_${k}.csv`;
  used.add(file);
  // a word on its own is said in its citation form ("and" as /ænd/, not the weak /ənd/)
  const phrases = /\s/.test(text) ? g2p.toPhrases(text) : [{ segments: g2p.word(text, false).map((s, i, a) => (i === a.length - 1 ? { ...s, wordEnd: true } : s)), intonation: "statement" as const, pause: 0.3 }];
  const planned = E.planPhrases(phrases, { body, t0: 0.25, rate: o.rate, f0: F0[o.body] });
  const plan = o.slowRamps ? Y.slowRamps(planned, o.rate) : planned;
  const r = await Y.render(wasm, plan, { body, f0: F0[o.body] });
  const kin = S.kinematics(r, rig, A.VoiceModel.articFromArray);
  const sig = S.signals(kin, rig, { deg: 0, seed: 1 }, [pv.x, pv.y, pv.z], o.smooth);
  const res = S.sample(sig, spec);
  writeFileSync(join(out, file), X.toCsv(res, rig.sites, plan.segments));
  // the paths, for re-timing before differentiating (compare.py)
  const P = S.paths(kin, { deg: 0, seed: 1 }, [pv.x, pv.y, pv.z], o.smooth);
  const nS = kin.nS, nk = Math.ceil(kin.n / KIN_DECIMATE);
  const kb = new Float32Array(nk * nS * 6);
  for (let j = 0; j < nk; j++) {
    const i = j * KIN_DECIMATE;
    for (let s = 0; s < nS; s++) {
      const o6 = (j * nS + s) * 6, o3 = (i * nS + s) * 3;
      kb[o6] = P.W[o3];
      kb[o6 + 1] = P.W[o3 + 1];
      kb[o6 + 2] = P.W[o3 + 2];
      kb[o6 + 3] = P.angs[i * nS + s];
      kb[o6 + 4] = P.twists[i * nS + s];
      kb[o6 + 5] = P.rolls[i * nS + s];
    }
  }
  const kinFile = file.replace(/\.csv$/, ".kin.f32");
  writeFileSync(join(out, kinFile), new Uint8Array(kb.buffer));
  const segs = plan.segments;
  index.items[text] = {
    file,
    kinFile,
    kinFs: r.fs / KIN_DECIMATE,
    kinFrames: nk,
    kinT0: r.times[0],
    transcription: Y.transcription(plan),
    speechStart: segs.length ? segs[0].t0 : 0,
    speechEnd: segs.length ? segs[segs.length - 1].t1 : 0,
    duration: r.times[r.n - 1],
  };
  // keep the index current, so a stopped run resumes
  writeFileSync(indexPath, JSON.stringify(index, null, 1));
  const el = (performance.now() - t0) / 1000;
  console.log(`${done}/${all.length}  ${text}  →  ${index.items[text].transcription}  (${el.toFixed(0)} s)`);
}
writeFileSync(indexPath, JSON.stringify(index, null, 1));
console.log(`${all.length} items in ${out}`);
