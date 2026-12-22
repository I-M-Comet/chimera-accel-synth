/**
 * How fast the articulators move in the engine's slow speech, with and without synth.ts slowRamps
 * (docs/accel.md 12.4, "램프도 늘이기"): each articulator's peak speed over eight words, the median,
 * against rate 1's, beside a linear stretch's (1 / the phones' length ratio).
 *
 *   bun accel/tools/ramp_speeds.ts
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
const R = fileURLToPath(new URL("../../", import.meta.url));
const { initChimera } = await import(`${R}/src/wasm/chimera.ts`);
const bytes = readFileSync(`${R}/src/wasm/chimera.wasm`);
await initChimera(bytes);
const wasm = new WebAssembly.Module(bytes);
const E = await import(`${R}/src/wasm/engine.ts`);
const Y = await import(`${R}/accel/src/synth.ts`);
const body = { female: 0, child: 0 };
const WORDS = ["ˈmama", "ˈbɑbi", "ˈtɑpɑ", "ˈsiti", "ˈkɑdu", "ˈwɑlə", "ˈnoʊz", "ˈjɛs"];
const KEYS: [string, number][] = [["jaw", 0], ["tbY", 2], ["ttY", 4], ["lipAp", 7]];
async function peaks(rate: number, slow: boolean) {
  const out: number[][] = [];
  let len = 0;
  for (const w of WORDS) {
    let plan = E.planPhrases([{ segments: E.tokenizeIpa(w), intonation: "statement", pause: 0.3 }], { body, t0: 0.2, rate, f0: 112 });
    if (slow) plan = Y.slowRamps(plan, rate);
    const tr = await Y.render(wasm, plan, { body, f0: 112 });
    const seg = plan.segments;
    len += seg[seg.length - 1].t1 - seg[0].t0;
    out.push(KEYS.map(([, k]) => {
      let v = 0;
      for (let i = 1; i < tr.n; i++) v = Math.max(v, Math.abs(tr.artic[i * tr.nArtic + k] - tr.artic[(i - 1) * tr.nArtic + k]) * tr.fs);
      return v;
    }));
  }
  return { med: KEYS.map((_, j) => out.map((r) => r[j]).sort((a, b) => a - b)[out.length >> 1]), len: len / WORDS.length };
}
const base = await peaks(1, false);
console.log("phones' length (mean of words), peak speed of each articulator / rate 1's (median of words); linear stretch: 1/k");
for (const [rate, slow] of [[1, false], [0.5, false], [0.5, true], [0.33, false], [0.33, true]] as [number, boolean][]) {
  const p = await peaks(rate, slow);
  const k = p.len / base.len;
  console.log(`rate ${rate}${slow ? " slow ramps" : ""}: length x${k.toFixed(2)} (linear stretch: speed x${(1 / k).toFixed(2)});  ` + KEYS.map(([n], j) => `${n} x${(p.med[j] / base.med[j]).toFixed(2)}`).join("  "));
}
