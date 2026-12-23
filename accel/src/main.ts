/**
 * The SSI accelerometer page (/accel/): type a sentence, the engine says it (offline, every
 * control step kept), virtual accelerometers on the face's skin read it, and the head and the
 * traces play back together. See accel/src/sensors.ts for the sites and how they move.
 */
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { chimeraModule, initChimera } from "../../src/wasm/chimera.ts";
import type { BodyMix, HumanArtic } from "../../src/wasm/types.ts";

const statusEl = document.getElementById("status")!;
const setStatus = (s: string, err = false) => {
  statusEl.textContent = s;
  statusEl.classList.toggle("err", err);
};

try {
  await initChimera();
} catch (e) {
  setStatus(`엔진을 불러오지 못했습니다: ${(e as Error).message}`, true);
  throw e;
}
// these read the engine's tables when imported
const [E, A, H, S, Y, PL, X] = await Promise.all([
  import("../../src/wasm/engine.ts"),
  import("../../src/ui/analysis.ts"),
  import("../../src/ui/render/anatomy3d.ts"),
  import("./sensors.ts"),
  import("./synth.ts"),
  import("./plot.ts"),
  import("./export.ts"),
]);
type Rendered = import("./synth.ts").Rendered;
type Kinematics = import("./sensors.ts").Kinematics;
type Signals = import("./sensors.ts").Signals;
type Output = import("./sensors.ts").Output;

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const num = (id: string) => Number($<HTMLInputElement>(id).value);
const checked = (id: string) => $<HTMLInputElement>(id).checked;

const BODIES: Record<string, BodyMix> = { male: { female: 0, child: 0 }, female: { female: 1, child: 0 }, child: { female: 0, child: 1 } };
/** speaking pitch per body (as `chimera render text`) */
const F0: Record<string, number> = { male: 112, female: 205, child: 250 };
const VIEW = { pressure: false, particles: false, grid: false, calipers: false };
const g2p = new E.EnglishG2P();
void g2p.load().catch(() => {});

// ------------------------------------------------------------------ the 3D view
const glCanvas = $<HTMLCanvasElement>("gl");
const labels = $<HTMLCanvasElement>("labels");
const lctx = labels.getContext("2d")!;
const viewEl = $("view");
const gl = new THREE.WebGLRenderer({ canvas: glCanvas, antialias: true });
gl.outputColorSpace = THREE.LinearSRGBColorSpace;
gl.setClearColor(0x000000, 1);
const head = new H.Anatomy3D();
head.drawing.mounted = true; // the voice's own nods off: the head moves only by the sway set here
head.facing = -1; // the home view looks at the left side, where the sensors are
head.centred = true;
// the head's lines (and the sensors) in a group the head's sway turns
const swayGroup = new THREE.Group();
swayGroup.matrixAutoUpdate = false;
head.scene.add(swayGroup);
head.scene.remove(head.headGroup);
swayGroup.add(head.headGroup);
const sensorGroup = new THREE.Group();
swayGroup.add(sensorGroup);
const camera = head.camera;
const controls = new OrbitControls(camera, glCanvas);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.screenSpacePanning = true;
controls.minDistance = 15;
controls.maxDistance = 220;

let bodyName = "male";
let model = new A.VoiceModel(BODIES.male, 48000);
let rig = new S.SensorRig(model, head);
const home = () => {
  const p = head.poses(model);
  // the lower face from the front-left (the sensors' side), closer than the app's framing
  const d = p.home.distanceTo(p.target) * 0.7;
  const target = p.target.clone().add(new THREE.Vector3(2.5 * model.tract.scale, -2.5 * model.tract.scale, -1));
  camera.position.copy(target).add(new THREE.Vector3(0.78, 0.18, -0.6).normalize().multiplyScalar(d));
  controls.target.copy(target);
  controls.update();
};
glCanvas.addEventListener("dblclick", home);

/** each sensor drawn: a small box on its axes and the three axes as lines */
interface SensorMesh {
  group: THREE.Group;
  trail: THREE.Line;
}
let meshes: SensorMesh[] = [];
function buildSensorMeshes(): void {
  for (const m of meshes) {
    sensorGroup.remove(m.group, m.trail);
    m.group.traverse((o) => {
      if (o instanceof THREE.Mesh || o instanceof THREE.LineSegments) {
        o.geometry.dispose();
        (o.material as THREE.Material).dispose();
      }
    });
    m.trail.geometry.dispose();
    (m.trail.material as THREE.Material).dispose();
  }
  const k = model.tract.scale;
  meshes = rig.sites.map((s) => {
    const group = new THREE.Group();
    group.matrixAutoUpdate = false;
    const box = new THREE.Mesh(new THREE.BoxGeometry(0.62 * k, 0.62 * k, 0.24 * k), new THREE.MeshBasicMaterial({ color: s.color, fog: false, transparent: true, opacity: 0.9 }));
    group.add(box);
    const L = 1.3 * k;
    const pts = [0, 0, 0, L, 0, 0, 0, 0, 0, 0, L, 0, 0, 0, 0, 0, 0, L];
    const cols = [1, 0.42, 0.42, 1, 0.42, 0.42, 0.49, 0.9, 0.53, 0.49, 0.9, 0.53, 0.31, 0.71, 0.95, 0.31, 0.71, 0.95];
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
    geo.setAttribute("color", new THREE.Float32BufferAttribute(cols, 3));
    group.add(new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ vertexColors: true, fog: false })));
    const trail = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: s.color, fog: false, transparent: true, opacity: 0.55 }));
    sensorGroup.add(group, trail);
    return { group, trail };
  });
}

// ------------------------------------------------------------------ state
let rendered: Rendered | null = null;
let kin: Kinematics | null = null;
let sig: Signals | null = null;
let out: Output | null = null;
let lastText = "";
let lastKind = "en";
let t = 0;
let playing = false;
let audioCtx: AudioContext | null = null;
let audioBuf: AudioBuffer | null = null;
let audioSrc: AudioBufferSourceNode | null = null;
let audioStart = 0;
let audioOffset = 0;

const plot = new PL.Plot($<HTMLCanvasElement>("plot"));
plot.onSeek = (s) => seek(s);

const tEnd = () => (rendered ? rendered.times[rendered.n - 1] : 0);

/** the articulation at time s (linear between the control steps) */
function articAt(s: number): HumanArtic {
  if (!rendered) return { ...H.REST_ARTIC };
  const r = rendered;
  const u = (s - r.times[0]) * r.fs;
  const i = Math.max(0, Math.min(r.n - 2, Math.floor(u))), w = Math.max(0, Math.min(1, u - i));
  const arr = new Float32Array(r.nArtic);
  for (let j = 0; j < r.nArtic; j++) arr[j] = r.artic[i * r.nArtic + j] * (1 - w) + r.artic[(i + 1) * r.nArtic + j] * w;
  return A.VoiceModel.articFromArray(arr);
}

const pivotNow = (): [number, number, number] => {
  const p = head.pivot(model);
  return [p.x, p.y, p.z];
};
const sway = () => ({ deg: num("sway"), seed: num("seed") });
const spec = () => ({ fs: num("fs"), cutoff: num("cutoff"), noise: num("noise"), bias: num("bias"), gravity: checked("gravity"), seed: num("seed") });

/** whose tilt the boards take: "" the five's shared fit, else one participant's own */
const tiltWho = () => $<HTMLSelectElement>("tiltWho").value;
for (const p of Object.keys(S.ARTIC_TILT_PEOPLE)) $("tiltWho").append(new Option(`${p} 본인`, p));

/** the sites' movement: "" the engine's own, "shared" scaled per axis (SHIFT_SCALE), "own" the tilt's
 * person's extra movement (ARTIC_SHIFT_PEOPLE, fitted on top of their own tilt, so only with it), "filter"
 * the tilt's person's curves and filter in synth time with the movement fitted with them (ARTIC_FILTER_PEOPLE:
 * the tilt too, in place of their straight tilt) */
const shiftWho = () => $<HTMLSelectElement>("shiftWho").value;

function readCoupling(): void {
  for (const k of ["corner", "subJaw", "subTongueY", "subTongueX", "subHyoid", "lipTilt", "articTilt"] as const) rig.coupling[k] = num(k);
  rig.tiltTable = S.ARTIC_TILT_PEOPLE[tiltWho()] ?? S.ARTIC_TILT;
  const sel = $<HTMLSelectElement>("shiftWho");
  const own = sel.querySelector<HTMLOptionElement>("option[value=own]")!, filt = sel.querySelector<HTMLOptionElement>("option[value=filter]")!;
  own.disabled = !S.ARTIC_SHIFT_PEOPLE[tiltWho()];
  filt.disabled = !S.ARTIC_FILTER_PEOPLE[tiltWho()];
  if ((own.disabled && shiftWho() === "own") || (filt.disabled && shiftWho() === "filter")) sel.value = "";
  rig.coupling.shiftScale = shiftWho() === "shared" ? 1 : 0;
  const f = shiftWho() === "filter" ? S.ARTIC_FILTER_PEOPLE[tiltWho()] : undefined;
  rig.tiltCurve = f?.tilt ?? null;
  rig.tiltFilter = f?.filter ?? null;
  rig.shiftTable = shiftWho() === "own" ? S.ARTIC_SHIFT_PEOPLE[tiltWho()] : (f?.shift ?? null);
}

// ------------------------------------------------------------------ the pipeline
async function generate(): Promise<void> {
  const text = $<HTMLInputElement>("text").value;
  const kind = $<HTMLSelectElement>("kind").value as import("./synth.ts").TextKind;
  const body = $<HTMLSelectElement>("body").value;
  const go = $<HTMLButtonElement>("go");
  go.disabled = true;
  stop();
  try {
    setStatus("음소 변환…");
    const phrases = await Y.textToPhrases(text, kind, g2p);
    if (!phrases.length) {
      setStatus("말할 음소가 없습니다", true);
      return;
    }
    if (body !== bodyName) {
      model.dispose();
      bodyName = body;
      model = new A.VoiceModel(BODIES[body], 48000);
      rig = new S.SensorRig(model, head);
      kin = null; // the last body's
      buildSensorMeshes();
      home();
    }
    readCoupling();
    const plan = E.planPhrases(phrases, { body: BODIES[body], t0: 0.25, rate: num("rate") || 1, f0: F0[body] });
    const r = await Y.render(chimeraModule(), plan, { body: BODIES[body], f0: F0[body], onProgress: (f) => setStatus(`엔진 계산 ${(f * 100).toFixed(0)}%`) });
    setStatus("센서 계산…");
    await new Promise((res) => setTimeout(res, 0));
    rendered = r;
    lastText = text;
    lastKind = kind;
    audioBuf = null;
    kin = S.kinematics(r, rig, A.VoiceModel.articFromArray);
    recompute();
    t = 0;
    for (const id of ["play", "csv", "json"]) $<HTMLButtonElement>(id).disabled = false;
    setStatus(`${Y.transcription(plan)}  ·  ${tEnd().toFixed(2)} s`);
  } catch (e) {
    console.error(e);
    setStatus(`실패: ${(e as Error).message}`, true);
  } finally {
    go.disabled = false;
  }
}

/** positions → accelerations (after a change to the motion settings) */
function recompute(): void {
  if (!kin) return;
  sig = S.signals(kin, rig, sway(), pivotNow(), num("smooth"));
  resample();
  // the sensors' paths, decimated
  meshes.forEach((m, s) => {
    const pts: number[] = [];
    for (let i = 0; i < kin!.n; i += 3) {
      const o = (i * kin!.nS + s) * 3;
      pts.push(kin!.pos[o], kin!.pos[o + 1], kin!.pos[o + 2]);
    }
    m.trail.geometry.dispose();
    m.trail.geometry = new THREE.BufferGeometry();
    m.trail.geometry.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
  });
}

/** accelerations → the sensor's readings (after a change to the sensor settings) */
function resample(): void {
  if (!sig || !rendered) return;
  out = S.sample(sig, spec());
  plot.set({ out, sites: rig.sites, segments: rendered.plan.segments, removeMean: checked("demean"), shared: checked("shared") });
}

// ------------------------------------------------------------------ playback
function ensureAudio(): void {
  if (!audioCtx) audioCtx = new AudioContext();
  if (!audioBuf && rendered) {
    audioBuf = audioCtx.createBuffer(1, rendered.audio.length, rendered.audioFs);
    audioBuf.copyToChannel(rendered.audio as Float32Array<ArrayBuffer>, 0);
  }
}

function startAudio(): void {
  stopAudio();
  if (!checked("sound") || Number($<HTMLSelectElement>("speed").value) !== 1 || !rendered) return;
  ensureAudio();
  const ctx = audioCtx!;
  void ctx.resume();
  audioSrc = ctx.createBufferSource();
  audioSrc.buffer = audioBuf;
  audioSrc.connect(ctx.destination);
  audioStart = ctx.currentTime + 0.02;
  audioOffset = t;
  audioSrc.start(audioStart, Math.max(0, t));
}

function stopAudio(): void {
  if (audioSrc) {
    try {
      audioSrc.stop();
    } catch {
      // already ended
    }
    audioSrc.disconnect();
    audioSrc = null;
  }
}

function play(): void {
  if (!rendered) return;
  if (t >= tEnd() - 1e-3) t = 0;
  playing = true;
  startAudio();
  $("play").textContent = "❚❚ 정지";
}

function stop(): void {
  playing = false;
  stopAudio();
  $("play").textContent = "▶ 재생";
}

function seek(s: number): void {
  t = Math.max(0, Math.min(tEnd(), s));
  if (playing) startAudio();
}

// ------------------------------------------------------------------ readouts
const readout = $("readout");
function drawReadout(): void {
  const o = out;
  const rows = rig.sites.map((s, i) => {
    let cells = "<td>–</td><td>–</td><td>–</td><td>–</td>";
    if (o) {
      const k = Math.max(0, Math.min(o.n - 1, Math.round((t - o.t[0]) * o.fs)));
      const b = (k * o.nS + i) * 3;
      const v = [o.data[b], o.data[b + 1], o.data[b + 2]];
      const g = checked("gravity") ? 1 : 0;
      cells = v.map((x) => `<td>${(x * 1000).toFixed(0)}</td>`).join("") + `<td>${((Math.hypot(...v) - g) * 1000).toFixed(0)}</td>`;
    }
    return `<tr><td><span class="dot" style="background:${s.color}"></span>${s.tag} ${s.name}</td>${cells}</tr>`;
  });
  readout.innerHTML = `<table><tr><th>센서</th><th>X mg</th><th>Y mg</th><th>Z mg</th><th>|a|${checked("gravity") ? "−1g" : ""} mg</th></tr>${rows.join("")}</table>`;
}

// ------------------------------------------------------------------ the frame loop
let w = 0, h = 0, dpr = 1;
function fit(): void {
  const b = viewEl.getBoundingClientRect();
  dpr = Math.min(2, window.devicePixelRatio || 1);
  w = Math.max(1, b.width);
  h = Math.max(1, b.height);
  gl.setPixelRatio(dpr);
  gl.setSize(w, h, false);
  labels.width = Math.round(w * dpr);
  labels.height = Math.round(h * dpr);
  head.resize(w, h);
}
new ResizeObserver(fit).observe(viewEl);

const tmp = new THREE.Vector3();
const basis = new THREE.Matrix4(), turn = new THREE.Matrix4(), twist = new THREE.Matrix4(), roll = new THREE.Matrix4();
let last = performance.now();
let readoutTick = 0;
function frame(now: number): void {
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  if (playing && rendered) {
    if (audioSrc && audioCtx) t = audioOffset + Math.max(0, audioCtx.currentTime - audioStart);
    else t += dt * Number($<HTMLSelectElement>("speed").value);
    if (t >= tEnd()) {
      if (checked("loop")) {
        t = 0;
        startAudio();
      } else {
        t = tEnd();
        stop();
      }
    }
  }
  // the head
  const a = articAt(t);
  const f = model.frame(a);
  head.face.update(null, dt);
  head.update(model, f, a, null, VIEW, dt);
  // the head's sway about its pivot
  const R = S.swayAt(sway(), t), pv = pivotNow();
  const M = new THREE.Matrix4().set(R[0], R[1], R[2], 0, R[3], R[4], R[5], 0, R[6], R[7], R[8], 0, 0, 0, 0, 1);
  swayGroup.matrix.makeTranslation(pv[0], pv[1], pv[2]).multiply(M).multiply(new THREE.Matrix4().makeTranslation(-pv[0], -pv[1], -pv[2]));
  swayGroup.matrixWorldNeedsUpdate = true;
  // the sensors
  const nS = rig.sites.length;
  const pos = new Float64Array(nS * 3), ang = new Float64Array(nS), tw = new Float64Array(nS), ro = new Float64Array(nS);
  // where the readings have them (the tilt filter included, which pose alone cannot give)
  if (kin) S.poseAt(kin, t, pos, ang, tw, ro);
  else rig.pose(a, pos, ang, f, tw, ro);
  rig.sites.forEach((s, i) => {
    const m = meshes[i];
    if (!m) return;
    const [ax, ay, az] = s.axes;
    basis.makeBasis(new THREE.Vector3(...ax), new THREE.Vector3(...ay), new THREE.Vector3(...az));
    turn.makeRotationZ(ang[i]);
    twist.makeRotationAxis(new THREE.Vector3(...ax).normalize(), tw[i]);
    roll.makeRotationX(ro[i]);
    m.group.matrix.copy(roll).multiply(turn).multiply(twist).multiply(basis).setPosition(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]);
    m.group.matrixWorldNeedsUpdate = true;
    m.trail.visible = checked("trails") && !!kin;
  });
  controls.update();
  gl.render(head.scene, camera);
  // labels at the sensors
  lctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  lctx.clearRect(0, 0, w, h);
  lctx.font = "bold 13px ui-sans-serif, system-ui, sans-serif";
  lctx.textBaseline = "middle";
  rig.sites.forEach((s, i) => {
    tmp.set(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]).applyMatrix4(sensorGroup.matrixWorld).project(camera);
    if (tmp.z > 1) return;
    const x = ((tmp.x + 1) / 2) * w, y = ((1 - tmp.y) / 2) * h;
    lctx.fillStyle = "rgba(0,0,0,0.65)";
    lctx.beginPath();
    lctx.arc(x - 16, y - 12, 9, 0, 2 * Math.PI);
    lctx.fill();
    lctx.fillStyle = s.color;
    lctx.textAlign = "center";
    lctx.fillText(s.tag, x - 16, y - 12);
  });
  // the phone now
  const seg = rendered?.plan.segments.find((g) => t >= g.t0 && t < g.t1);
  $("phone").textContent = seg ? seg.ipa : "";
  $("time").textContent = `${t.toFixed(3)} / ${tEnd().toFixed(3)} s`;
  plot.draw(t);
  if (++readoutTick % 4 === 0) drawReadout();
  requestAnimationFrame(frame);
}

// ------------------------------------------------------------------ controls
$("form").addEventListener("submit", (e) => {
  e.preventDefault();
  void generate();
});
$("play").addEventListener("click", () => (playing ? stop() : play()));
window.addEventListener("keydown", (e) => {
  if (e.code === "Space" && !(e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement || e.target instanceof HTMLButtonElement)) {
    e.preventDefault();
    if (playing) stop();
    else play();
  }
});
$("speed").addEventListener("change", () => playing && startAudio());
$("sound").addEventListener("change", () => playing && startAudio());
for (const id of ["fs", "cutoff", "noise", "bias", "gravity", "demean", "shared"]) $(id).addEventListener("change", resample);
$("seed").addEventListener("change", recompute);
for (const id of ["smooth", "sway"]) $(id).addEventListener("change", recompute);
for (const id of ["corner", "subJaw", "subTongueY", "subTongueX", "subHyoid", "lipTilt", "articTilt", "tiltWho", "shiftWho"])
  $(id).addEventListener("change", () => {
    readCoupling();
    if (rendered) kin = S.kinematics(rendered, rig, A.VoiceModel.articFromArray);
    recompute();
  });

// ------------------------------------------------------------------ export
function download(name: string, text: string, type: string): void {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const el = document.createElement("a");
  el.href = url;
  el.download = name;
  el.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
const stamp = () => new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);

$("csv").addEventListener("click", () => {
  if (!out || !rendered) return;
  // with a BOM, so Excel reads the IPA as UTF-8
  download(`chimera-accel-${stamp()}.csv`, "﻿" + X.toCsv(out, rig.sites, rendered.plan.segments), "text/csv");
});

$("json").addEventListener("click", () => {
  if (!out || !rendered) return;
  const meta = X.toMeta({
    text: lastText,
    textKind: lastKind,
    body: bodyName,
    transcription: Y.transcription(rendered.plan),
    segments: rendered.plan.segments,
    engineRate: Y.ENGINE_FS,
    controlRate: rendered.fs,
    spec: spec(),
    smoothHz: num("smooth"),
    swayDeg: num("sway"),
    coupling: rig.coupling,
    tiltFit: shiftWho() === "filter" ? `${tiltWho()} curves + filter` : tiltWho() || "shared",
    shiftFit: shiftWho() === "own" || shiftWho() === "filter" ? tiltWho() : shiftWho() || "none",
    sites: rig.sites,
  });
  download(`chimera-accel-${stamp()}.json`, JSON.stringify(meta, null, 2), "application/json");
});

// ------------------------------------------------------------------ start
buildSensorMeshes();
fit();
home();
requestAnimationFrame(frame);
$<HTMLButtonElement>("go").disabled = false;
setStatus("준비됨");
void generate();
