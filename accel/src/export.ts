/**
 * The readings as files: a CSV of samples (time, the phone being said, each sensor's X, Y, Z in
 * g) and the metadata that says what they are (sites, axes, settings).
 */
import type { PlannedSegment } from "../../src/wasm/types.ts";
import type { Coupling, Output, SensorSite, SensorSpec } from "./sensors.ts";

export function csvHeader(sites: readonly SensorSite[]): string[] {
  return ["time_s", "phone", ...sites.flatMap((s) => ["x", "y", "z"].map((c) => `${s.id}_${c}_g`))];
}

/** One row per sample; `phone` is the planned segment the sample falls in (empty between them). */
export function toCsv(out: Output, sites: readonly SensorSite[], segments: readonly PlannedSegment[]): string {
  const lines = [csvHeader(sites).join(",")];
  const segs = [...segments].sort((a, b) => a.t0 - b.t0);
  const nc = out.nS * 3;
  let j = 0;
  for (let i = 0; i < out.n; i++) {
    const ti = out.t[i];
    while (j < segs.length && segs[j].t1 <= ti) j++;
    const ph = j < segs.length && ti >= segs[j].t0 ? segs[j].ipa : "";
    const row = [ti.toFixed(4), ph.includes(",") ? `"${ph}"` : ph];
    for (let c = 0; c < nc; c++) row.push(out.data[i * nc + c].toFixed(6));
    lines.push(row.join(","));
  }
  return lines.join("\n") + "\n";
}

export interface MetaInput {
  text: string;
  textKind: string;
  body: string;
  transcription: string;
  segments: readonly PlannedSegment[];
  engineRate: number;
  controlRate: number;
  spec: SensorSpec;
  smoothHz: number;
  swayDeg: number;
  coupling: Coupling;
  /** whose tilt (`ARTIC_TILT`'s "shared", a participant of `ARTIC_TILT_PEOPLE`, or "<participant> curves + filter":
   * `ARTIC_FILTER_PEOPLE`'s) */
  tiltFit: string;
  /** the sites' movement: "none" the engine's own, "shared" scaled (`SHIFT_SCALE`, `coupling.shiftScale`),
   * else the participant whose extra movement it takes (`ARTIC_SHIFT_PEOPLE`, or `ARTIC_FILTER_PEOPLE`'s with its filter) */
  shiftFit: string;
  sites: readonly SensorSite[];
}

export function toMeta(m: MetaInput): object {
  return {
    generator: "CHIMERA SSI accelerometer MVP (accel/)",
    text: m.text,
    textKind: m.textKind,
    body: m.body,
    transcription: m.transcription,
    segments: m.segments,
    engine: { sampleRate: m.engineRate, controlRate: m.controlRate },
    sensor: m.spec,
    trajectorySmoothingHz: m.smoothHz,
    headSwayDeg: m.swayDeg,
    coupling: m.coupling,
    tiltFit: m.tiltFit,
    shiftFit: m.shiftFit,
    units: "accelerations in g (1 g = 9.80665 m/s²); positions in cm",
    frame: "head frame: x forward, y up, z out of the right side of the face (the left side is −z); glottis at the origin",
    axes: "per sensor, as the worn boards: Z out of the skin, Y along the skin towards the board's connector (the participant's left), X = Y × Z (down along the skin on the face, back towards the neck under the chin)",
    assumptions: [
      "S1 and S3 follow points of the engine's upper and lower lip outlines; S4 the jaw's rotation alone",
      "S2 takes `coupling.corner` of the mouth corner's movement, the rest from the jaw-carried skin",
      "S1-S3 also turn (about the head's lateral axis) and twist (about the board's own X axis) with the lips and jaw, as fitted to the recordings' gyroscopes (sensors.ts LIP_TILT), scaled by `coupling.lipTilt`",
      "S5 (under the chin) is not in the engine's anatomy: an assumed coupling to the jaw, tongue body and hyoid",
      "S1-S5 also tilt with all 12 of the mouth's articulators, about the head's forward and lateral axes, as fitted to the recordings' accelerometers (`tiltFit`: \"shared\", sensors.ts ARTIC_TILT, shared by the five participants, or one participant's own fit, ARTIC_TILT_PEOPLE; or \"<participant> curves + filter\": that participant's tilt as a curve of each of the 12 articulators and lateral plus a straight filter of their values up to 80 ms before and after (synth time), ARTIC_FILTER_PEOPLE), scaled by `coupling.articTilt`",
      "S1-S5's own movement (`shiftFit`): the engine's, or scaled per head axis as fitted to the five's accelerometers (\"shared\", sensors.ts SHIFT_SCALE, by `coupling.shiftScale`), or plus a participant's fitted extra movement with the 12 articulators (ARTIC_SHIFT_PEOPLE, fitted on top of that participant's own tilt; with a curves + filter tilt, the movement fitted with it, ARTIC_FILTER_PEOPLE)",
      "REF moves only with the head",
    ],
    sites: m.sites.map((s) => ({ id: s.id, name: s.name, restCm: s.rest, axisX: s.axes[0], axisY: s.axes[1], axisZ: s.axes[2] })),
  };
}
