/**
 * Text → the engine's articulators over time, offline: the planner's gestures run through an
 * engine instance of its own (as the AudioWorklet runs one), one control step at a time, so every
 * step's articulation is kept (the live telemetry comes at ~60 Hz, too coarse to differentiate
 * twice). The sound comes along, for listening in sync.
 *
 * Import after `initChimera()` (the planners read the engine's tables).
 */
import { writeGestures } from "../../src/wasm/wire.ts";
import { EnglishG2P, lyricsToSyllables, planPhrases, tokenizeIpa, turkishPhrases } from "../../src/wasm/engine.ts";
import type { BodyMix, Plan, Segment, Syllable } from "../../src/wasm/types.ts";
import type { ArticTrack } from "./sensors.ts";

/** the engine's sample rate here; its control step is 64 samples, so 750 frames per second */
export const ENGINE_FS = 48000;
export const CONTROL_BLOCK = 64;

export type TextKind = "en" | "ko" | "tr" | "ipa";

export interface PhraseIn {
  segments: Segment[];
  intonation?: "statement" | "question" | "flat";
  pause?: number;
}

/** Hangul (and anything else the sung front ends read) through the syllable front ends, as speech. */
export function syllablesToPhrases(syls: readonly Syllable[]): PhraseIn[] {
  const out: PhraseIn[] = [];
  let cur: Segment[] = [];
  const flush = () => {
    if (cur.length) out.push({ segments: cur, intonation: "statement", pause: 0.3 });
    cur = [];
  };
  for (const s of syls) {
    if (s.melisma) continue;
    const segs = [...s.onset, s.nucleus, ...s.coda].map((g) => ({ ...g }));
    if (!segs.length) continue;
    if (s.wordEnd) segs[segs.length - 1].wordEnd = true;
    cur.push(...segs);
    if (s.phraseEnd) flush();
  }
  flush();
  return out;
}

/** Text of a kind → phrases for the planner. English waits for the dictionary (letter-to-sound if it fails). */
export async function textToPhrases(text: string, kind: TextKind, g2p: EnglishG2P): Promise<PhraseIn[]> {
  if (!text.trim()) return [];
  if (kind === "ipa") {
    return text
      .split(/[/|\n]/)
      .map((p) => p.trim())
      .filter(Boolean)
      .map((p) => ({ segments: tokenizeIpa(p), intonation: "statement" as const, pause: 0.3 }))
      .filter((p) => p.segments.length);
  }
  if (kind === "tr") return turkishPhrases(text);
  if (kind === "ko") return syllablesToPhrases(lyricsToSyllables(text, "en"));
  try {
    await g2p.load();
  } catch {
    // letter-to-sound rules until the dictionary loads
  }
  return g2p.toPhrases(text);
}

/**
 * A plan said at `rate` < 1 with the movements between its phones slowed as much: the gestures' ramps
 * and release holds lengthened by 1/rate. The engine's planner lengthens only the phones at rate < 1
 * and shortens these only at rate > 1 (planner.rs `shorten_timing`), so its slow speech moves as fast
 * and holds longer. Pitch and breath gestures keep theirs, as there. The articulators' own speed
 * (their second-order dynamics, ~10–13 Hz) is kept: slowed too, the whole would be a linear stretch.
 */
export function slowRamps(plan: Plan, rate: number): Plan {
  if (!(rate > 0 && rate < 1)) return plan;
  const gestures = plan.gestures.map((g) =>
    g.targets.f0 !== undefined || g.targets.breath !== undefined
      ? g
      : { ...g, rampIn: g.rampIn / rate, rampOut: g.rampOut / rate, ...(g.releaseHold !== undefined ? { releaseHold: g.releaseHold / rate } : {}) },
  );
  return { ...plan, gestures };
}

export function transcription(plan: Plan): string {
  return plan.segments.map((s) => s.ipa).join(" ");
}

export interface Rendered extends ArticTrack {
  plan: Plan;
  body: BodyMix;
  audioFs: number;
  audio: Float32Array;
}

type Fn = (...a: number[]) => number;
type Exports = { memory: WebAssembly.Memory } & Record<string, Fn>;

/**
 * Run a plan through an engine instance of its own and keep every control step's articulation.
 * The plan's times are the voice clock's (plan with a `t0` for rest before it); `tail`: rest kept
 * after it ends (s).
 */
export async function render(
  module: WebAssembly.Module,
  plan: Plan,
  o: { body: BodyMix; f0: number; tail?: number; onProgress?: (done: number) => void },
): Promise<Rendered> {
  const inst = (await WebAssembly.instantiate(module, {})) as unknown as WebAssembly.Instance;
  const x = inst.exports as unknown as Exports;
  const h = x.engine_new(ENGINE_FS);
  try {
    x.engine_set_body(h, o.body.female, o.body.child);
    const vals = new Float64Array(x.memory.buffer, x.engine_values(h), 32).fill(NaN);
    vals[0] = o.f0;
    x.engine_set_source(h);
    const count = writeGestures(x.memory.buffer, x.engine_records(h), plan.gestures, 4000);
    // times relative to the voice clock now (0): plan time is voice time
    x.engine_schedule(h, count, 0, 1);
    const n = Math.ceil(((plan.end + (o.tail ?? 0.4)) * ENGINE_FS) / CONTROL_BLOCK);
    const audio = new Float32Array(n * CONTROL_BLOCK);
    const times = new Float64Array(n);
    let nArtic = 17;
    let artic = new Float32Array(n * nArtic);
    let last = performance.now();
    for (let i = 0; i < n; i++) {
      const p = x.engine_render(h, CONTROL_BLOCK);
      audio.set(new Float32Array(x.memory.buffer, p, CONTROL_BLOCK), i * CONTROL_BLOCK);
      const tp = x.engine_telemetry(h);
      const head = new Float64Array(x.memory.buffer, tp, 16);
      if (i === 0 && head[11] !== nArtic) {
        nArtic = head[11];
        artic = new Float32Array(n * nArtic);
      }
      times[i] = head[10];
      artic.set(new Float64Array(x.memory.buffer, tp + 16 * 8, nArtic), i * nArtic);
      // keep the page responsive
      if (performance.now() - last > 40) {
        o.onProgress?.(i / n);
        await new Promise((r) => setTimeout(r, 0));
        last = performance.now();
      }
    }
    o.onProgress?.(1);
    return { fs: ENGINE_FS / CONTROL_BLOCK, n, nArtic, artic, times, plan, body: o.body, audioFs: ENGINE_FS, audio };
  } finally {
    x.engine_free(h);
  }
}
