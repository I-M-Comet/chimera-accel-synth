/**
 * The engine's articulators per item, for the gyro fits (accel/tools/gyrofit): each list's distinct
 * Content said as synth-batch.ts says it (the same G2P with the labelled pronunciations, plan, body
 * and rate), its 17 articulators kept every 3rd control step (250 Hz: the frames of synth-batch's
 * .kin.f32, the same clock).
 *
 *   bun accel/tools/gyrofit/artic-dump.ts --list <data>/word/Word_List_session_1.csv --out <results>/gyrofit/artic
 *
 * Writes <out>/<slug>_<n>.artic.f32 per item (float32 little-endian, frames × 17) and
 * <out>/index.json (the articulators' keys; Content → file, frames, fs, t0, transcription).
 * The list parsing and pronunciations are synth-batch.ts's, copied: keep them in step.
 */
import { readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { initChimera } from "../../../src/wasm/chimera.ts";

const root = fileURLToPath(new URL("../../../", import.meta.url));

function args(): { lists: string[]; out: string; body: string; fs: number; rate: number; smooth: number; force: boolean } {
  const a = process.argv.slice(2);
  const o = { lists: [] as string[], out: "", body: "male", fs: 111, rate: 1, smooth: 12, force: false };
  for (let i = 0; i < a.length; i++) {
    const v = a[i + 1];
    switch (a[i]) {
      case "--list": o.lists.push(v); i++; break;
      case "--out": o.out = v; i++; break;
      case "--body": o.body = v; i++; break;
      case "--fs": o.fs = Number(v); i++; break;
      case "--rate": o.rate = Number(v); i++; break;
      case "--smooth": o.smooth = Number(v); i++; break;
      case "--force": o.force = true; break;
      default: throw new Error(`unknown argument ${a[i]}`);
    }
  }
  if (!o.lists.length || !o.out) throw new Error("usage: --list <csv> [--list …] --out <dir> [--body male] [--fs 111] [--rate 1] [--smooth 12] [--force]");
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
const E = await import("../../../src/wasm/engine.ts");
const A = await import("../../../src/ui/analysis.ts");
const H = await import("../../../src/ui/render/anatomy3d.ts");
const S = await import("../../src/sensors.ts");
const Y = await import("../../src/synth.ts");
const X = await import("../../src/export.ts");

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
const pv = head.pivot(model);
const spec = { ...S.DEFAULT_SPEC, fs: o.fs, cutoff: 0.45 * o.fs, noise: 0, bias: 0, gravity: true };

const out = resolve(o.out);
mkdirSync(out, { recursive: true });
const indexPath = join(out, "index.json");
const all = [...new Set(items.map((r) => r.text))];
const index: Record<string, { file: string; frames: number; fs: number; t0: number; transcription: string }> = {};
const KIN_DECIMATE = 3;
let done = 0;
const t0 = performance.now();
for (const text of all) {
  done++;
  const phrases = /\s/.test(text) ? g2p.toPhrases(text) : [{ segments: g2p.word(text, false).map((s, i, a) => (i === a.length - 1 ? { ...s, wordEnd: true } : s)), intonation: "statement" as const, pause: 0.3 }];
  const plan = E.planPhrases(phrases, { body, t0: 0.25, rate: o.rate, f0: F0[o.body] });
  const r = await Y.render(wasm, plan, { body, f0: F0[o.body] });
  const nk = Math.ceil(r.n / KIN_DECIMATE);
  const kb = new Float32Array(nk * r.nArtic);
  for (let j = 0; j < nk; j++) for (let c = 0; c < r.nArtic; c++) kb[j * r.nArtic + c] = r.artic[j * KIN_DECIMATE * r.nArtic + c];
  const file = `${slug(text)}_${done}.artic.f32`;
  writeFileSync(join(out, file), new Uint8Array(kb.buffer));
  index[text] = { file, frames: nk, fs: r.fs / KIN_DECIMATE, t0: r.times[0], transcription: Y.transcription(plan) };
  if (done % 50 === 0) console.log(`${done}/${all.length}  ${text}  (${((performance.now() - t0) / 1000).toFixed(0)} s)`);
}
writeFileSync(indexPath, JSON.stringify({ keys: E.ARTIC_KEYS, items: index }, null, 1));
console.log(`${all.length} items in ${out}`);
