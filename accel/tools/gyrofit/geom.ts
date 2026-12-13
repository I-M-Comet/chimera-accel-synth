/**
 * Per item of an artic-dump.ts folder: the lip outline's geometry every 2nd frame (125 Hz), for the
 * candidate regressors of fit_candidates.py. Columns: phi (the jaw's angle), tan1 / tan3 (the upper /
 * lower lip outline's tangent at sensor 1 / 3, from rest), chord1 / chord3 (the outline's chord
 * there), s1dx, s1dy, s3dx, s3dy (the outline points' displacement), cdx, cdy, cdz (the mouth
 * corner's); rad and cm.
 *
 *   bun accel/tools/gyrofit/geom.ts <results>/gyrofit/artic
 *
 * Writes <dir>/<slug>_<n>.geom.f32 per item and <dir>/geom.json.
 */
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
const R = fileURLToPath(new URL("../../../", import.meta.url));
const { initChimera } = await import(R + "src/wasm/chimera.ts");
await initChimera(readFileSync(R + "src/wasm/chimera.wasm"));
const A = await import(R + "src/ui/analysis.ts");
const H = await import(R + "src/ui/render/anatomy3d.ts");
const P = await import(R + "src/ui/render/profile.ts");

const dir = process.argv[2];
const ix = JSON.parse(readFileSync(join(dir, "index.json"), "utf8"));
const nA = ix.keys.length;
const model = new A.VoiceModel({ female: 0, child: 0 }, 48000);
const head = new H.Anatomy3D();
type V = { x: number; y: number };
const at = (p: readonly V[], u: number): V => {
  const i = Math.max(0, Math.min(p.length - 2, Math.floor(u))), t = u - i;
  return { x: p[i].x + (p[i + 1].x - p[i].x) * t, y: p[i].y + (p[i + 1].y - p[i].y) * t };
};
const tang = (p: readonly V[], i: number) => Math.atan2(p[i + 1].y - p[i - 1].y, p[i + 1].x - p[i - 1].x);
const chord = (p: readonly V[], i: number, j: number) => Math.atan2(p[j].y - p[i].y, p[j].x - p[i].x);
const wrap = (a: number) => Math.atan2(Math.sin(a), Math.cos(a));

function row(a: ReturnType<typeof A.VoiceModel.articFromArray>): number[] {
  const f = model.frame(a);
  const e = head.lipEdges(model, a, 24);
  const ul = at(f.upperLip, 9), ll = at(f.lowerLip, 10);
  return [P.jawAngle(model, a.jaw), tang(f.upperLip, 9), tang(f.lowerLip, 10), chord(f.upperLip, 6, 11), chord(f.lowerLip, 6, 11), ul.x, ul.y, ll.x, ll.y, e.upper[0], e.upper[1], e.upper[2]];
}
const rest = row(H.REST_ARTIC);
const NC = rest.length, DEC = 2;
const out: Record<string, { file: string; frames: number; fs: number }> = {};
let n = 0;
const t0 = performance.now();
for (const [text, it] of Object.entries<any>(ix.items)) {
  const art = new Float32Array(readFileSync(join(dir, it.file)).buffer.slice(0));
  const nf = Math.ceil(it.frames / DEC);
  const g = new Float32Array(nf * NC);
  const arr = new Float32Array(nA);
  for (let j = 0; j < nf; j++) {
    for (let c = 0; c < nA; c++) arr[c] = art[j * DEC * nA + c];
    const r = row(A.VoiceModel.articFromArray(arr));
    for (let c = 0; c < NC; c++) g[j * NC + c] = c >= 1 && c <= 4 ? wrap(r[c] - rest[c]) : r[c] - rest[c] + (c === 0 ? rest[0] : 0);
  }
  const file = it.file.replace(".artic.f32", ".geom.f32");
  writeFileSync(join(dir, file), new Uint8Array(g.buffer));
  out[text] = { file, frames: nf, fs: it.fs / DEC };
  if (++n % 100 === 0) console.log(`${n}  ${((performance.now() - t0) / 1000).toFixed(0)} s`);
}
writeFileSync(join(dir, "geom.json"), JSON.stringify({ cols: ["phi", "tan1", "tan3", "chord1", "chord3", "s1dx", "s1dy", "s3dx", "s3dy", "cdx", "cdy", "cdz"], items: out }));
console.log("done", n, "rest", rest.map((v) => v.toFixed(3)).join(" "));
