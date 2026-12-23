/**
 * Virtual skin-mounted accelerometers on the CHIMERA head, for silent-speech (SSI) data.
 *
 * Five sites on the participant's LEFT side (the layout of a five-sensor SSI study) and a
 * reference on the forehead:
 *  1. just above the upper lip, 1 cm left of the midline;
 *  2. just lateral to the left corner of the mouth;
 *  3. halfway between the lower lip and the tip of the chin, 1 cm left of the midline;
 *  4. the midpoint of the left mandible's lower border;
 *  5. halfway between the tip of the chin and the hyoid, 1 cm left of the midline;
 *  R. the forehead (moves only with the head: a reference for head motion and gravity).
 *
 * Body cm throughout (x forward, y up, z out of the RIGHT side of the face, so the left side is
 * −z; glottis at the origin), as src/ui/render/anatomy3d.ts. Each sensor's axes are the worn
 * boards' (`axesFor`): Z out of the skin, Y along the skin towards the board's connector (the
 * participant's left), X = Y × Z (down along the skin on the face, back towards the neck under
 * the chin).
 *
 * How each site moves with the articulators (the engine's own geometry where it has one):
 *  - 1 follows a point of the upper lip's outline (protrusion, raising), 3 one of the lower lip's
 *    (the jaw, the lower lip's own movement);
 *  - 2 takes a share (`corner`) of the mouth corner's movement (spreading, rounding, the jaw) and
 *    the rest from the face's skin as the jaw carries it;
 *  - 1–3 also turn and twist with the lips as the recordings' gyroscopes say (`LIP_TILT`, scaled
 *    by `lipTilt`): 1 tips up as the lip protrudes, 2 twists as the lips spread, 3 with both;
 *  - 4 is on the bone: the jaw's rotation about the condyle, nothing else;
 *  - 5 is NOT in the engine's anatomy (its skin under the jaw does not follow the tongue or the
 *    hyoid): an assumed coupling, a share of the jaw plus the tongue body's and the hyoid's
 *    movement (`sub*` gains). Treat its signal as a placeholder model;
 *  - on top of all that, 1–5 tilt with all 12 of the mouth's articulators as the recordings'
 *    accelerometers say (`ARTIC_TILT`, scaled by `articTilt`): a correction fitted to data, not
 *    anatomy, for what the rules above leave out;
 *  - optionally (off by default), each site's own movement scaled per head axis (`SHIFT_SCALE`,
 *    `shiftScale`) or one participant's fitted extra movement with the 12 articulators
 *    (`ARTIC_SHIFT_PEOPLE`, `SensorRig.shiftTable`): fitted to the recordings, accel/docs/accel.md §14.8;
 *  - or (off by default) one participant's tilt as a curve of each articulator instead of a straight
 *    gain, with the extra movement fitted with it (`ARTIC_CURVE_PEOPLE`, `SensorRig.tiltCurve`), and
 *    a straight filter of the articulators in the synthesis's time on top (`ARTIC_FILTER_PEOPLE`,
 *    `SensorRig.tiltFilter`).
 */
import type { ArticKey, HumanArtic, HumanFrame } from "../../src/wasm/types.ts";
import type { VoiceModel } from "../../src/ui/analysis.ts";
import type { Vec } from "../../src/ui/render/geom.ts";
import { type Anatomy3D, REST_ARTIC } from "../../src/ui/render/anatomy3d.ts";
import { buildProfile, jawAngle } from "../../src/ui/render/profile.ts";
import { NEUTRAL } from "../../src/wasm/engine.ts";
import TILT_FIT from "./articTilt.generated.json";
import TILT_PEOPLE from "./articTiltPeople.generated.json";
import SHIFT_FIT from "./shiftScale.generated.json";
import SHIFT_PEOPLE from "./articShiftPeople.generated.json";
import CURVE_PEOPLE from "./articCurvePeople.generated.json";
import FILTER_PEOPLE from "./articFilterPeople.generated.json";

export type V3 = [number, number, number];
/** standard gravity, m/s² */
export const G = 9.80665;

export interface SensorSite {
  id: string;
  /** short label drawn at the sensor */
  tag: string;
  name: string;
  color: string;
  /** rest position (body cm, head frame) */
  rest: V3;
  /** the sensor's axes at rest, columns X, Y, Z (unit vectors in the head frame) */
  axes: [V3, V3, V3];
}

/** How the sites the engine's geometry does not carry follow the articulators (see the file's notes). */
export interface Coupling {
  /** share of the mouth corner's movement sensor 2 takes (the rest: the jaw-carried skin) */
  corner: number;
  /** share of the jaw's rotation the skin under the chin follows */
  subJaw: number;
  /** under-chin skin rise per cm of tongue-body rise */
  subTongueY: number;
  /** under-chin skin advance per cm of tongue-body advance */
  subTongueX: number;
  /** share of the hyoid's rise the under-chin skin follows */
  subHyoid: number;
  /** share of the fitted lip-driven rotation of sensors 1–3 (`LIP_TILT`): 1 as fitted, 0 none */
  lipTilt: number;
  /** share of the fitted tilt of sensors 1–5 with all 12 articulators (`ARTIC_TILT`): 1 as fitted, 0 none */
  articTilt: number;
  /** share of the fitted scaling of sensors 1–5's own movement per head axis (`SHIFT_SCALE`): 0 the
   * engine's movement as it is (the default), 1 as fitted */
  shiftScale: number;
}

export const DEFAULT_COUPLING: Readonly<Coupling> = { corner: 0.6, subJaw: 0.6, subTongueY: 0.25, subTongueX: 0.15, subHyoid: 0.5, lipTilt: 1, articTilt: 1, shiftScale: 0 };

/** a rotation as a sum of terms: `jaw` a share of the jaw's rotation φ, the lips' in degrees per unit from rest */
export interface TiltGains {
  jaw?: number;
  lipAp?: number;
  lipProt?: number;
  lipWidth?: number;
}

/**
 * How the boards round the lips turn with the lips, beyond riding their outline points: `turn`
 * about the head's lateral axis (as the jaw turns; added to the turn a site already takes) and
 * `twist` about the board's own X axis (down along the skin).
 *
 * Fitted to the recordings' gyroscopes (data/hybrid_accel_5ch_emg_6ch: gyro X and Y at 131 counts
 * per °/s; Z was not saved). 3 500 word trials of 5 participants, each against its word's engine
 * articulators re-timed as compare.py does; both band-passed 0.3–2 Hz (the boards' tilt; least
 * squares, timing errors shrink the gains, so these are on the low side). A term is kept when every
 * leave-one-participant-out fit agrees on its sign. Variance of the turn/twist angle explained,
 * leave-one-participant-out (a mismatched word's articulators: null): S1 0.13 (0.01), S2 0.11
 * (0.00), S3 0.09 (0.02). S2 turns about its own X (spreading turns the cheek beside the corner),
 * hardly about the lateral axis. accel/docs/accel.md §13.
 */
export const LIP_TILT: Readonly<Record<"S1" | "S2" | "S3", { turn?: TiltGains; twist?: TiltGains }>> = {
  S1: { turn: { jaw: -0.7, lipProt: 12.7 }, twist: { jaw: 0.48, lipAp: 0.48, lipWidth: 3.4 } },
  S2: { twist: { jaw: 0.45, lipProt: 2.0, lipWidth: 14.6 } },
  S3: { turn: { jaw: 0.37, lipAp: 2.8, lipWidth: 3.8 }, twist: { lipAp: 1.4, lipProt: 5.7, lipWidth: 6.0 } },
};

/** the articulators `ARTIC_TILT` reads: the jaw, the lips and the tongue, and the larynx */
export const TILT_ARTICS = ["jaw", "lipAp", "lipProt", "lipWidth", "labiodental", "tbX", "tbY", "ttX", "ttY", "ttCurl", "root", "larynx"] as const;
export type TiltArtic = (typeof TILT_ARTICS)[number];

/** a board's fitted tilt: degrees per unit change of each articulator from the engine's NEUTRAL */
export interface ArticTilt {
  /** about the head's forward axis x (a roll: the board tips towards the face's side or its middle) */
  x: Readonly<Record<TiltArtic, number>>;
  /** about the head's lateral axis z (added to the site's turn) */
  z: Readonly<Record<TiltArtic, number>>;
}

/**
 * How each board tilts with all 12 of the mouth's articulators, beyond what the rest of this model
 * gives it (the outlines it rides, the jaw's turns, `LIP_TILT`): a correction learned from data,
 * standing in for what the engine's articulators leave out (the jaw's slide forward, the skin's
 * own pull). Shared by the five participants of data/hybrid_accel_5ch_emg_6ch, fitted to their
 * accelerometers' 0.3–2 Hz band (the boards' tilt; 2 500 word trials, sessions 1–5) by
 * accel/tools/gyrofit/fit_tilt12.py, which writes articTilt.generated.json (regenerate, never
 * edit). Rotation about the head's vertical axis does not move a still board's gravity reading and
 * is not fitted. Timed by the speech spans at threshold 0.2 (since 2026-12-22; gyrofit/paths.py FRAC).
 * R² of the measured tilt on 100 words left out of the fit, the model before → with it: S1 31.7 →
 * 40.9 %, S2 −3.7 → 14.0 %, S3 1.5 → 15.8 %, S4 −39.2 → 15.3 %, S5 12.1 → 20.4 %; fitted without the
 * participant scored too: 38.2, 5.3, 7.1, 6.7, 16.3 %. accel/docs/accel.md §14.8.
 */
export const ARTIC_TILT: TiltTable = TILT_FIT.sensors;

/** the boards' tilts, one per sensor */
export type TiltTable = Readonly<Record<"S1" | "S2" | "S3" | "S4" | "S5", ArticTilt>>;

/**
 * Each participant's own tilt: fitted as `ARTIC_TILT` is but to that person's word trials of sessions
 * 1–5 only (fit_tilt12.py, articTiltPeople.generated.json: regenerate, never edit), for a person's
 * recordings against their own tilt (`SensorRig.tiltTable`; synth-batch.ts --tilt-table). R² of the
 * measured tilt on the 100 new words, re-synthesized (tilt_person.py), mean of the five, shared → own:
 * S1 41.0 → 46.8 %, S2 13.8 → 28.7 %, S3 15.4 → 27.9 %, S4 13.9 → 28.6 %, S5 20.6 → 28.5 %.
 */
export const ARTIC_TILT_PEOPLE: Readonly<Record<string, TiltTable>> = TILT_PEOPLE.people;

/** per head axis (x forward, y up, z lateral), how much of a site's own movement to keep */
export type ShiftScale = Readonly<Record<"S1" | "S2" | "S3" | "S4" | "S5", Readonly<{ x: number; y: number; z: number }>>>;

/**
 * How much of the engine's own movement of each site the recordings' accelerometers keep, per head
 * axis, on top of `ARTIC_TILT`: shared by the five participants, fitted to their 0.3–20 Hz band
 * (2 500 word trials, sessions 1–5) by accel/tools/gyrofit/fit_shift12.py, which writes
 * shiftScale.generated.json (regenerate, never edit). An axis the engine does not move a site along
 * keeps 1. Mostly below 1, the up–down most (the engine's movements are faster than the measured,
 * and the fit can only scale them). Applied as `coupling.shiftScale` says (0 by default). R² of the
 * measured 0.3–20 Hz band on 100 words left out of the fit, re-synthesized (score_shift.py), mean of
 * the 25 person × sensor cells: 3.5 → 14.4 % (0.3–2 Hz: 21.5 → 22.0 %). accel/docs/accel.md §14.8.
 */
export const SHIFT_SCALE: ShiftScale = SHIFT_FIT.sensors;

/** per articulator: the 12 of `TILT_ARTICS` always, others (lateral) where a table has them */
export type PerArtic<T> = Readonly<Record<TiltArtic, T>> & Readonly<Partial<Record<ArticKey, T>>>;

/** a site's fitted extra movement: mm per unit change of each articulator from the engine's NEUTRAL, along the head's x, y, z */
export interface ArticShift {
  x: PerArtic<number>;
  y: PerArtic<number>;
  z: PerArtic<number>;
}

/** the sites' fitted extra movements, one per sensor */
export type ShiftTable = Readonly<Record<"S1" | "S2" | "S3" | "S4" | "S5", ArticShift>>;

/**
 * Each participant's own extra movement of the sites beyond the engine's, with the 12 articulators
 * (`SensorRig.shiftTable`; synth-batch.ts --shift-table): fitted on top of that person's own tilt
 * (`ARTIC_TILT_PEOPLE`) to their word trials of sessions 1–5, 0.3–20 Hz, by fit_shift12.py
 * (articShiftPeople.generated.json: regenerate, never edit). R² of the measured 0.3–20 Hz band on the
 * 100 new words, re-synthesized (score_shift.py), mean of the 25 cells, the person's own tilt alone →
 * with it: 9.9 → 22.8 % (fitted for all five instead, in the fit's linear model: 21.7 %).
 * accel/docs/accel.md §14.8.
 */
export const ARTIC_SHIFT_PEOPLE: Readonly<Record<string, ShiftTable>> = SHIFT_PEOPLE.people;

/** per articulator: [degrees per unit, then degrees per scaled curved term] */
export type CurveCoefs = PerArtic<readonly number[]>;

/**
 * The boards' tilt as a curve of each articulator instead of a straight gain (a one-layer KAN):
 * φ(a) = c₀·a + Σ_m c_m·scale_m·N_m(a) degrees, N_m the curved terms of a natural cubic spline on the
 * articulator's knots (straight beyond its end knots; no knots: straight only), taken from NEUTRAL.
 */
export interface CurveTilt {
  /** the articulators it reads (`TILT_ARTICS` if not given) */
  articulators?: readonly ArticKey[];
  /** per articulator, the spline's knots (articulator values); none: straight only */
  knots: PerArtic<readonly number[]>;
  /** per articulator, each curved term's scale (two fewer than its knots) */
  scales: PerArtic<readonly number[]>;
  /** per sensor, about the head's forward axis x and lateral axis z */
  sensors: Readonly<Record<"S1" | "S2" | "S3" | "S4" | "S5", Readonly<{ x: CurveCoefs; z: CurveCoefs }>>>;
}

/** one axis's curved tilt (degrees) at an articulation, the sum of the curves, not taken from NEUTRAL */
export function curveTilt(c: CurveTilt, coef: CurveCoefs, a: Readonly<Partial<Record<ArticKey, number>>>): number {
  let v = 0;
  for (const n of c.articulators ?? TILT_ARTICS) {
    const w = coef[n]!, xi = c.knots[n]!, sc = c.scales[n]!, x = a[n]!, K = xi.length;
    v += w[0] * x;
    if (K > 2) {
      // ESL 5.4–5.5: d_k = ((x − ξ_k)₊³ − (x − ξ_K)₊³) / (ξ_K − ξ_k), N_m = d_m − d_{K−1}
      const d = (k: number) => (Math.max(x - xi[k], 0) ** 3 - Math.max(x - xi[K - 1], 0) ** 3) / (xi[K - 1] - xi[k]);
      const last = d(K - 2);
      for (let m = 0; m < K - 2; m++) v += w[1 + m] * sc[m] * (d(m) - last);
    }
  }
  return v;
}

/**
 * Each participant's tilt as curves of the 12 articulators, and the extra movement of the sites fitted with
 * it: both jointly to their word trials of sessions 1–5 at 0.3–20 Hz, by gyrofit/fit_shift_spline.py
 * (articCurvePeople.generated.json: regenerate, never edit), for `SensorRig.tiltCurve` and `shiftTable`
 * (synth-batch.ts --curve-table). Re-synthesized, the new words of session 6 score R² 26.1 % at 0.3–20 Hz
 * (mean of 25 person × sensor cells; the straight own tilt + own shift: 22.8 %), above it in all 25 cells.
 * accel/docs/accel.md §14.8 (조음값별 곡선, 곡선 기울기를 합성기에 넣기).
 */
export const ARTIC_CURVE_PEOPLE: Readonly<Record<string, Readonly<{ tilt: CurveTilt; shift: ShiftTable }>>> = Object.fromEntries(
  Object.entries(CURVE_PEOPLE.people).map(([p, v]) => [p, { tilt: { knots: CURVE_PEOPLE.knots, scales: CURVE_PEOPLE.scales, sensors: v.tilt }, shift: v.shift }]),
);

/**
 * A straight filter of the articulators in the synthesis's time, added to the boards' tilt: at each
 * frame, Σ over articulators and lags of w·(a(t + lag) − NEUTRAL) degrees, the track's ends held. In
 * synth time because the synthesizer knows its own clock, not the speaker's: fitted with each trial's
 * lags stretched by its measured/synth length, as its articulators are. Added before the paths are
 * smoothed, as fitted.
 */
export interface TiltFilter {
  /** the lags (ms, synth time; positive: the articulator's value that much later) */
  lagsMs: readonly number[];
  /** per sensor, about the head's forward axis x and lateral axis z, per articulator: degrees per unit at each lag */
  sensors: Readonly<Partial<Record<"S1" | "S2" | "S3" | "S4" | "S5", Readonly<{ x: Readonly<Partial<Record<ArticKey, readonly number[]>>>; z: Readonly<Partial<Record<ArticKey, readonly number[]>>> }>>>>;
}

/**
 * Each participant's curved tilt with a straight filter in the synthesis's time on top (±80 ms: ±210 ms
 * of the speakers' at the median stretch), and the extra movement of the sites fitted with them: all
 * jointly to their word trials of sessions 1–5 at 0.3–20 Hz, with the 12 articulators and lateral, by
 * gyrofit/fit_filter.py (articFilterPeople.generated.json: regenerate, never edit), for
 * `SensorRig.tiltCurve`, `tiltFilter` and `shiftTable` (synth-batch.ts --curve-table). Re-synthesized,
 * the new words of session 6 score R² 28.8 % at 0.3–20 Hz (mean of 25 person × sensor cells; the curves
 * alone, `ARTIC_CURVE_PEOPLE`: 26.1 %), above them in all 25 cells; 2–20 Hz 0.1 % (−2.6 %).
 * accel/docs/accel.md §14.8 (합성 시간 필터를 합성기에 넣기).
 */
export const ARTIC_FILTER_PEOPLE: Readonly<Record<string, Readonly<{ tilt: CurveTilt; filter: TiltFilter; shift: ShiftTable }>>> = Object.fromEntries(
  Object.entries(FILTER_PEOPLE.people).map(([p, v]) => [
    p,
    {
      tilt: { articulators: FILTER_PEOPLE.articulators as ArticKey[], knots: FILTER_PEOPLE.knots, scales: FILTER_PEOPLE.scales, sensors: v.tilt },
      filter: { lagsMs: FILTER_PEOPLE.lagsMs, sensors: v.filter },
      shift: v.shift,
    },
  ]),
);

/** the upper lip's outline point sensor 1 rides on (index into HumanFrame.upperLip: 6 is the lips' edge, 11 under the nose) */
const UL_U = 9;
/** the lower lip's outline point sensor 3 rides on (HumanFrame.lowerLip: 6 the edge, 11 the chin's crease) */
const LL_U = 10;

const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const scale = (a: V3, s: number): V3 => [a[0] * s, a[1] * s, a[2] * s];
const len = (a: V3) => Math.hypot(a[0], a[1], a[2]);
const unit = (a: V3): V3 => scale(a, 1 / (len(a) || 1));

/**
 * A board's axes (X, Y, Z) twisted by ang (radians) about its X axis, right-handed: Y towards Z.
 * The axes are a right-handed triad, so X × Y = Z and X × Z = −Y.
 */
export function twisted(axes: readonly [V3, V3, V3] | readonly V3[], ang: number): [V3, V3, V3] {
  const [X, Y, Z] = axes;
  if (!ang) return [X, Y, Z];
  const c = Math.cos(ang), s = Math.sin(ang);
  return [X, [c * Y[0] + s * Z[0], c * Y[1] + s * Z[1], c * Y[2] + s * Z[2]], [c * Z[0] - s * Y[0], c * Z[1] - s * Y[1], c * Z[2] - s * Y[2]]];
}

/** the point at fractional index u of a polyline */
function atIdx(p: readonly Vec[], u: number): Vec {
  const i = Math.max(0, Math.min(p.length - 2, Math.floor(u)));
  const t = u - i;
  return { x: p[i].x + (p[i + 1].x - p[i].x) * t, y: p[i].y + (p[i + 1].y - p[i].y) * t };
}

/** the polyline's direction at (fractional) index u */
function tangentAt(p: readonly Vec[], u: number): Vec {
  const i = Math.max(0, Math.min(p.length - 1, Math.round(u)));
  const a = p[Math.max(0, i - 1)], b = p[Math.min(p.length - 1, i + 1)];
  const l = Math.hypot(b.x - a.x, b.y - a.y) || 1;
  return { x: (b.x - a.x) / l, y: (b.y - a.y) / l };
}

/** rotate (x, y) about c by ang (radians, counter-clockwise in the side view) */
function rot(x: number, y: number, c: Vec, ang: number): [number, number] {
  const dx = x - c.x, dy = y - c.y, cs = Math.cos(ang), sn = Math.sin(ang);
  return [c.x + dx * cs - dy * sn, c.y + dx * sn + dy * cs];
}

/** the side of each board its cable's connector is on, as worn: the participant's left (head frame) */
export const CONNECTOR_SIDE: V3 = [0, 0, -1];

/**
 * Which way the boards' Y axis points along the connector's line: +1 towards the connector, −1 away.
 *
 * +1 is what the recordings' gravity says (data/hybrid_accel_5ch_emg_6ch, 5 participants, 3 500
 * word trials, each sensor's mean reading at rest): X reads −0.9…−0.97 g on the three sensors
 * round the lips (X points down), Z −0.85…−0.94 g under the chin (Z points out of the skin), and
 * Y +0.26…+0.52 g on sensors 4 and 5, whose skin faces down and to the left, so the line towards
 * the connector rises there: Y points towards it. Pointing away (−1, as first described) would read
 * those as negative, and would make the triad left-handed, which a MEMS part never is.
 */
export const Y_TOWARDS_CONNECTOR = 1;

/**
 * A worn board's axes for its outward skin normal: Z out of the skin, Y along the skin on the
 * connector's line (`connector`, by default the participant's left, projected onto the skin),
 * X = (connector's line) × Z, which points down along the skin on the face and back towards the
 * neck under the chin. With `Y_TOWARDS_CONNECTOR` = 1, X = Y × Z.
 */
function axesFor(n: V3, connector: V3 = CONNECTOR_SIDE): [V3, V3, V3] {
  const Z = unit(n);
  const c = unit(sub(connector, scale(Z, dot(Z, connector))));
  const X = cross(c, Z);
  const Y = scale(c, Y_TOWARDS_CONNECTOR);
  return [X, Y, Z];
}

export class SensorRig {
  readonly sites: SensorSite[];
  /** the jaw's centre of rotation (body cm) */
  readonly condyle: Vec;
  private readonly k: number;
  private readonly ul0: Vec;
  private readonly ll0: Vec;
  private readonly corner0: V3;
  /** how much of the jaw's rotation the skin at sensor 2 takes (the head's own skinning weight) */
  private readonly w2: number;
  /** the boards' fitted tilt (`ARTIC_TILT`, shared by the five participants); one participant's own
   * fit (`ARTIC_TILT_PEOPLE`, fit_tilt12.py's articTilt_<person>.json) to compare against it */
  tiltTable: TiltTable = ARTIC_TILT;
  /** one participant's fitted extra movement of the sites (`ARTIC_SHIFT_PEOPLE`, fit_shift12.py's
   * articShift_<person>.json), or none */
  shiftTable: ShiftTable | null = null;
  /** one participant's tilt as curves of the articulators (`ARTIC_CURVE_PEOPLE`, fit_shift_spline.py's
   * articCurve_<person>.json) in place of `tiltTable`, or none */
  tiltCurve: CurveTilt | null = null;
  /** a straight filter of the articulators in the synthesis's time on top of the tilt (`ARTIC_FILTER_PEOPLE`,
   * fit_filter.py's articFilter_<person>.json), or none: `kinematics` adds it, `pose` does not */
  tiltFilter: TiltFilter | null = null;

  constructor(
    readonly model: VoiceModel,
    private readonly head: Anatomy3D,
    readonly coupling: Coupling = { ...DEFAULT_COUPLING },
  ) {
    const k = (this.k = model.tract.scale);
    const ph = model.bodyParams.pharynx;
    /** template height → body height (as the anatomy's bodyPoint) */
    const By = (Y: number) => (Y < 7 ? 7 - (7 - Y) * ph : Y) * k;
    this.condyle = model.tract.P(-2.5, 10.5);
    const a0 = REST_ARTIC;
    const f0 = model.frame(a0);
    const prof = buildProfile(model, f0, a0);

    // 1: above the upper lip
    this.ul0 = atIdx(f0.upperLip, UL_U);
    const p1 = this.lateral(this.ul0, -1 * k);
    const n1 = this.blendNormal(this.profileNormal(tangentAt(f0.upperLip, UL_U), this.ul0), p1);

    // 3: between the lower lip and the chin's tip
    this.ll0 = atIdx(f0.lowerLip, LL_U);
    const p3 = this.lateral(this.ll0, -1 * k);
    const n3 = this.blendNormal(this.profileNormal(tangentAt(f0.lowerLip, LL_U), this.ll0), p3);

    // 2: beside the left corner of the mouth (0.6 cm further out along the skin)
    const edges = head.lipEdges(model, a0, 24);
    this.corner0 = [edges.upper[0], edges.upper[1], edges.upper[2]];
    const z2 = this.corner0[2] - 0.6 * k;
    const y2 = this.corner0[1];
    const s2 = head.skinAt(model, y2, head.skinTurn(model, y2, this.corner0[0], z2));
    const p2: V3 = [s2 ? s2.x : this.corner0[0] - 0.4 * k, y2, z2];
    this.w2 = head.skinWeights(model, p2[0], p2[1]).jaw;
    const n2 = this.skinNormal(p2) ?? [0.6, 0, -0.8];

    // 4: the left mandible's lower border, halfway from the chin to the angle. The jaw's border is a
    // U in plan (anatomy3d: 7.5 cm forward at the chin, −0.6 at the angles, 5 cm out); halfway along
    // it is ~3.3 cm out, where the border is 3.7 cm high (template). The sensor sits just above it.
    const z4 = -3.3 * k;
    const y4 = By(4.05);
    const s4 = head.skinAt(model, y4, head.skinTurn(model, y4, 4 * k, z4));
    const p4: V3 = [s4 ? s4.x : 3.6 * k, y4, z4];
    // the board lies on the side of the jaw, facing out and ~35° down (the head shell's own normal;
    // the recordings' sensor 4 reads −0.38…−0.63 g on Z: 22–39° down). The participant's left goes
    // into the skin here, so its connector points along the cable: back along the border, which
    // rises towards the jaw's angle (anatomy3d's JAW_BORDER: ~20° between x 1.2 and 5.3). With it,
    // X reads −0.79 g at rest (recordings: −0.62…−0.87), not the −0.09 the participant's left gives.
    const n4 = this.skinNormal(p4) ?? [0.1, -0.6, -0.8];
    const jawBack: V3 = [-Math.cos((20 * Math.PI) / 180), Math.sin((20 * Math.PI) / 180), 0];

    // 5: under the chin, halfway along the skin from the chin's tip to over the hyoid
    const lower = prof.skinLower;
    const hy = prof.hyoid.reduce((s, p) => ({ x: s.x + p.x / prof.hyoid.length, y: s.y + p.y / prof.hyoid.length }), { x: 0, y: 0 });
    let iTip = 0, iHy = 0;
    for (let i = 0; i < lower.length; i++) {
      const p = lower[i];
      if (p.y > 3.5 * k && p.y < 5.6 * k && p.x > lower[iTip].x) iTip = i;
      if (Math.hypot(p.x - hy.x, p.y - hy.y) < Math.hypot(lower[iHy].x - hy.x, lower[iHy].y - hy.y)) iHy = i;
    }
    const [i0, i1] = iTip < iHy ? [iTip, iHy] : [iHy, iTip];
    const cum = [0];
    for (let i = i0 + 1; i <= i1; i++) cum.push(cum[cum.length - 1] + Math.hypot(lower[i].x - lower[i - 1].x, lower[i].y - lower[i - 1].y));
    const half = cum[cum.length - 1] / 2;
    let j = 1;
    while (j < cum.length - 1 && cum[j] < half) j++;
    const u5 = i0 + j - 1 + (half - cum[j - 1]) / Math.max(1e-9, cum[j] - cum[j - 1]);
    const m5 = atIdx(lower, u5);
    const p5: V3 = [m5.x, m5.y, -1 * k];
    const nxy5 = this.profileNormal(tangentAt(lower, u5), m5);
    const t5 = Math.sin((15 * Math.PI) / 180);
    const n5: V3 = [nxy5[0] * Math.cos(Math.asin(t5)), nxy5[1] * Math.cos(Math.asin(t5)), -t5];

    // R: the forehead, 1 cm left of the midline
    const upper = prof.skinUpper;
    let iR = 0;
    for (let i = 0; i < upper.length; i++) if (Math.abs(upper[i].y - By(17.6)) < Math.abs(upper[iR].y - By(17.6)) && upper[i].x > 0) iR = i;
    const pR = this.lateral(upper[iR], -1 * k);
    const nR = this.blendNormal(this.profileNormal(tangentAt(upper, iR), upper[iR]), pR);

    this.sites = [
      { id: "S1", tag: "1", name: "윗입술 위", color: "#ff7b72", rest: p1, axes: axesFor(n1) },
      { id: "S2", tag: "2", name: "입꼬리 옆", color: "#ffa657", rest: p2, axes: axesFor(n2) },
      { id: "S3", tag: "3", name: "아랫입술-턱끝 사이", color: "#d2a8ff", rest: p3, axes: axesFor(n3) },
      { id: "S4", tag: "4", name: "아래턱 하연 중점", color: "#7ee787", rest: p4, axes: axesFor(n4, jawBack) },
      { id: "S5", tag: "5", name: "턱끝-설골 사이 (가정 모델)", color: "#79c0ff", rest: p5, axes: axesFor(n5) },
      { id: "REF", tag: "R", name: "이마 (기준)", color: "#b1bac4", rest: pR, axes: axesFor(nR) },
    ];
  }

  /** A midline profile point moved to the skin at lateral z (the face curves back from the midline). */
  private lateral(mid: Vec, z: number): V3 {
    const m = this.model, h = this.head;
    const c = h.skinAt(m, mid.y, 0);
    const s = c ? h.skinAt(m, mid.y, h.skinTurn(m, mid.y, c.x, z)) : null;
    const dx = c && s ? Math.max(0, c.x - s.x) : 0;
    return [mid.x - dx, mid.y, z];
  }

  /** the side view's outward normal of the profile at p (away from the middle of the head) */
  private profileNormal(t: Vec, p: Vec): V3 {
    let n: V3 = [t.y, -t.x, 0];
    if (n[0] * p.x + n[1] * (p.y - 9 * this.k) < 0) n = [-n[0], -n[1], 0];
    return n;
  }

  /** The head shell's outward normal at p (finite differences of Anatomy3D.skinAt), or null off the shell. */
  private skinNormal(p: V3): V3 | null {
    const m = this.model, h = this.head, e = 0.2 * this.k, et = 0.03;
    const t = h.skinTurn(m, p[1], p[0], p[2]);
    const at = (y: number, tt: number): V3 | null => {
      const q = h.skinAt(m, y, tt);
      return q ? [q.x, y, q.z] : null;
    };
    const a = at(p[1] + e, t), b = at(p[1] - e, t), c = at(p[1], t + et), d = at(p[1], t - et), q = at(p[1], t);
    if (!a || !b || !c || !d || !q) return null;
    let n = unit(cross(sub(a, b), sub(c, d)));
    if (n[0] * q[0] + n[2] * q[2] < 0) n = scale(n, -1);
    return n;
  }

  /** the profile's normal in the side view, tilted out of it as the shell's normal is at p */
  private blendNormal(nxy: V3, p: V3): V3 {
    const ns = this.skinNormal(p);
    const nz = ns ? Math.max(-0.7, Math.min(0.7, ns[2])) : -0.25;
    const c = Math.sqrt(1 - nz * nz);
    return [nxy[0] * c, nxy[1] * c, nz];
  }

  /**
   * Where the sites are for an articulation: positions (body cm, head frame; `pos` holds 3 per
   * site), each site's turn about the head's lateral axis (radians: the jaw's share, the lips' for
   * sensors 1 and 3, the fitted tilt's), in `twist` if given its twist about its own rest X axis
   * and in `roll` if given its turn about the head's forward axis x (radians; the fitted tilt's).
   */
  pose(
    a: HumanArtic,
    pos: Float64Array | Float32Array,
    ang: Float64Array | Float32Array,
    f: HumanFrame = this.model.frame(a),
    twist?: Float64Array | Float32Array,
    roll?: Float64Array | Float32Array,
  ): void {
    const S = this.sites, C = this.condyle, k = this.k, cp = this.coupling;
    const phi = jawAngle(this.model, a.jaw);
    // the fitted tilt with all 12 articulators (tiltTable, ARTIC_TILT by default), radians
    const fitted = (g: ArticTilt["x"]) => {
      let v = 0;
      for (const n of TILT_ARTICS) v += g[n] * (a[n] - NEUTRAL[n]);
      return (cp.articTilt * v * Math.PI) / 180;
    };
    // or the curved tilt (tiltCurve), radians, from NEUTRAL
    const tc = this.tiltCurve;
    const curved = (g: CurveCoefs) => (tc ? (cp.articTilt * (curveTilt(tc, g, a) - curveTilt(tc, g, NEUTRAL)) * Math.PI) / 180 : 0);
    // the fitted extra movement along one head axis with the table's articulators (shiftTable), mm → cm
    const extra = (g: ArticShift["x"]) => {
      let v = 0;
      for (const n in g) v += g[n as ArticKey]! * (a[n as ArticKey] - NEUTRAL[n as ArticKey]);
      return 0.1 * v;
    };
    const put = (i: number, x: number, y: number, z: number, an: number, tw = 0) => {
      const id = S[i].id as keyof typeof ARTIC_TILT;
      const t = this.tiltTable[id];
      // the site's own movement from rest scaled per head axis (SHIFT_SCALE, shiftScale of the way), then its extra
      const sc = cp.shiftScale ? SHIFT_SCALE[id] : undefined, r = S[i].rest, w = cp.shiftScale;
      if (sc) {
        x = r[0] + (1 + w * (sc.x - 1)) * (x - r[0]);
        y = r[1] + (1 + w * (sc.y - 1)) * (y - r[1]);
        z = r[2] + (1 + w * (sc.z - 1)) * (z - r[2]);
      }
      const d = this.shiftTable?.[id];
      if (d) {
        x += extra(d.x);
        y += extra(d.y);
        z += extra(d.z);
      }
      pos[3 * i] = x;
      pos[3 * i + 1] = y;
      pos[3 * i + 2] = z;
      const cv = tc?.sensors[id];
      ang[i] = an + (cv ? curved(cv.z) : t ? fitted(t.z) : 0);
      if (twist) twist[i] = tw;
      if (roll) roll[i] = cv ? curved(cv.x) : t ? fitted(t.x) : 0;
    };
    // the lips' own turns and twists (LIP_TILT)
    const dAp = a.lipAp - REST_ARTIC.lipAp, dPr = a.lipProt - REST_ARTIC.lipProt, dWi = a.lipWidth - REST_ARTIC.lipWidth;
    const tilt = (g?: TiltGains) =>
      g ? cp.lipTilt * ((g.jaw ?? 0) * phi + (((g.lipAp ?? 0) * dAp + (g.lipProt ?? 0) * dPr + (g.lipWidth ?? 0) * dWi) * Math.PI) / 180) : 0;
    // 1: the upper lip's outline point
    const ul = atIdx(f.upperLip, UL_U);
    put(0, S[0].rest[0] + ul.x - this.ul0.x, S[0].rest[1] + ul.y - this.ul0.y, S[0].rest[2], tilt(LIP_TILT.S1.turn), tilt(LIP_TILT.S1.twist));
    // 2: the mouth corner's share, the jaw-carried skin's for the rest
    const e = this.head.lipEdges(this.model, a, 24);
    const r2 = S[1].rest;
    const [jx, jy] = rot(r2[0], r2[1], C, phi * this.w2);
    const c = cp.corner;
    put(1, r2[0] + c * (e.upper[0] - this.corner0[0]) + (1 - c) * (jx - r2[0]), r2[1] + c * (e.upper[1] - this.corner0[1]) + (1 - c) * (jy - r2[1]), r2[2] + c * (e.upper[2] - this.corner0[2]), phi * this.w2 * (1 - c * 0.5), tilt(LIP_TILT.S2.twist));
    // 3: the lower lip's outline point (the jaw carries the lower lip)
    const ll = atIdx(f.lowerLip, LL_U);
    put(2, S[2].rest[0] + ll.x - this.ll0.x, S[2].rest[1] + ll.y - this.ll0.y, S[2].rest[2], phi + tilt(LIP_TILT.S3.turn), tilt(LIP_TILT.S3.twist));
    // 4: on the bone
    const r4 = S[3].rest;
    const [x4, y4] = rot(r4[0], r4[1], C, phi);
    put(3, x4, y4, r4[2], phi);
    // 5: assumed coupling to the jaw, the tongue body and the hyoid
    const r5 = S[4].rest;
    const [x5, y5] = rot(r5[0], r5[1], C, phi);
    const dTx = (a.tbX - REST_ARTIC.tbX) * k, dTy = (a.tbY - REST_ARTIC.tbY) * k;
    const dHy = 0.6 * (a.larynx - REST_ARTIC.larynx) * k; // the hyoid rides 0.6 of the larynx (profile.ts)
    put(4, r5[0] + cp.subJaw * (x5 - r5[0]) + cp.subTongueX * dTx, r5[1] + cp.subJaw * (y5 - r5[1]) + cp.subTongueY * dTy + cp.subHyoid * dHy, r5[2], cp.subJaw * phi);
    // R: on the skull
    const rR = S[5].rest;
    put(5, rR[0], rR[1], rR[2], 0);
  }
}

// ------------------------------------------------------------------ kinematics → acceleration

/** The articulators over time, as the engine moved them (one frame per control step). */
export interface ArticTrack {
  /** frames per second */
  fs: number;
  n: number;
  nArtic: number;
  /** n × nArtic, in ArticKey order */
  artic: Float32Array;
  /** the voice clock (s) of each frame */
  times: Float64Array;
}

export interface Kinematics {
  fs: number;
  n: number;
  nS: number;
  times: Float64Array;
  /** n × S × 3: positions (body cm, head frame) */
  pos: Float32Array;
  /** n × S: each site's turn about the head's lateral axis (radians) */
  ang: Float32Array;
  /** n × S: each site's twist about its own rest X axis (radians) */
  twist: Float32Array;
  /** n × S: each site's turn about the head's forward axis x (radians) */
  roll: Float32Array;
}

/** Each site's path over a track (the head held still: see `HeadSway` for its own movement). */
export function kinematics(track: ArticTrack, rig: SensorRig, articFrom: (arr: ArrayLike<number>) => HumanArtic): Kinematics {
  const nS = rig.sites.length;
  const pos = new Float32Array(track.n * nS * 3), ang = new Float32Array(track.n * nS), twist = new Float32Array(track.n * nS), roll = new Float32Array(track.n * nS);
  const p = new Float64Array(nS * 3), an = new Float64Array(nS), tw = new Float64Array(nS), ro = new Float64Array(nS);
  const arts: HumanArtic[] = [];
  for (let i = 0; i < track.n; i++) {
    const a = articFrom(track.artic.subarray(i * track.nArtic, (i + 1) * track.nArtic));
    rig.pose(a, p, an, undefined, tw, ro);
    pos.set(p, i * nS * 3);
    ang.set(an, i * nS);
    twist.set(tw, i * nS);
    roll.set(ro, i * nS);
    if (rig.tiltFilter) arts.push(a);
  }
  if (rig.tiltFilter) addTiltFilter(rig.tiltFilter, arts, track.fs, rig, ang, roll);
  return { fs: track.fs, n: track.n, nS, times: track.times, pos, ang, twist, roll };
}

/**
 * The sites at voice time t (s) as `kinematics` left them, between its frames in a straight line, the ends
 * held: what to draw beside its readings. `SensorRig.pose` alone sees one articulation, so it lacks the
 * tilt filter's share. Arguments as `pose`'s.
 */
export function poseAt(kin: Kinematics, t: number, pos: Float64Array, ang: Float64Array, twist: Float64Array, roll: Float64Array): void {
  const u = (t - kin.times[0]) * kin.fs;
  const i = Math.max(0, Math.min(kin.n - 2, Math.floor(u))), w = Math.max(0, Math.min(1, u - i));
  const at = (src: Float32Array, m: number, out: Float64Array) => {
    for (let j = 0; j < m; j++) out[j] = src[i * m + j] * (1 - w) + src[(i + 1) * m + j] * w;
  };
  at(kin.pos, kin.nS * 3, pos);
  at(kin.ang, kin.nS, ang);
  at(kin.twist, kin.nS, twist);
  at(kin.roll, kin.nS, roll);
}

/** Adds a tilt filter's share to each site's turn (its z) and roll (its x), radians, over a track's articulations at fs. */
function addTiltFilter(tf: TiltFilter, arts: readonly HumanArtic[], fs: number, rig: SensorRig, ang: Float32Array, roll: Float32Array): void {
  const n = arts.length, nS = rig.sites.length, gain = (rig.coupling.articTilt * Math.PI) / 180;
  const lags = tf.lagsMs.map((ms) => Math.round((ms / 1000) * fs));
  const from = new Map<ArticKey, Float64Array>();
  const series = (k: ArticKey) => {
    let d = from.get(k);
    if (!d) from.set(k, (d = Float64Array.from(arts, (a) => a[k] - NEUTRAL[k])));
    return d;
  };
  for (let s = 0; s < nS; s++) {
    const c = tf.sensors[rig.sites[s].id as keyof TiltFilter["sensors"]];
    if (!c) continue;
    for (const [g, out] of [[c.z, ang], [c.x, roll]] as const) {
      const v = new Float64Array(n);
      for (const k in g) {
        const w = g[k as ArticKey]!, d = series(k as ArticKey);
        for (let m = 0; m < lags.length; m++) {
          const L = lags[m], wm = w[m] * gain;
          if (wm === 0) continue;
          for (let i = 0; i < n; i++) v[i] += wm * d[Math.max(0, Math.min(n - 1, i + L))];
        }
      }
      for (let i = 0; i < n; i++) out[i * nS + s] += v[i];
    }
  }
}

/** Slow random head movement (rotations about the neck): amplitude per axis (degrees) and a seed. */
export interface HeadSway {
  deg: number;
  seed: number;
}

/** a small seeded random generator (mulberry32) */
export function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** The head's rotation at time t (row-major 3×3): nod (about z), turn (about y), tilt (about x). */
export function swayAt(sw: HeadSway, t: number): number[] {
  if (sw.deg <= 0) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
  const r = rng(sw.seed * 7919 + 1);
  const ang = [0, 0, 0].map(() => {
    let v = 0;
    for (let j = 0; j < 3; j++) {
      const f = 0.15 + 1.1 * r(), ph = 2 * Math.PI * r();
      v += Math.sin(2 * Math.PI * f * t + ph) / 3;
    }
    return (v * sw.deg * Math.PI) / 180;
  });
  const [cz, sz, cy, sy, cx, sx] = [Math.cos(ang[0]), Math.sin(ang[0]), Math.cos(ang[1]), Math.sin(ang[1]), Math.cos(ang[2]), Math.sin(ang[2])];
  // R = Ry · Rz · Rx
  const Rz = [cz, -sz, 0, sz, cz, 0, 0, 0, 1];
  const Ry = [cy, 0, sy, 0, 1, 0, -sy, 0, cy];
  const Rx = [1, 0, 0, 0, cx, -sx, 0, sx, cx];
  return mul3(Ry, mul3(Rz, Rx));
}

function mul3(a: number[], b: number[]): number[] {
  const o = new Array<number>(9).fill(0);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let m = 0; m < 3; m++) o[3 * i + j] += a[3 * i + m] * b[3 * m + j];
  return o;
}

export interface Signals {
  fs: number;
  n: number;
  nS: number;
  times: Float64Array;
  /** n × S × 3, in g on the sensor's axes: what an accelerometer measures (specific force, gravity included) */
  f: Float32Array;
  /** n × S × 3, in g on the sensor's axes: the acceleration alone (gravity left out) */
  lin: Float32Array;
}

/** 2nd-order Butterworth low-pass coefficients (RBJ) for corner fc at rate fs: b0 b1 b2 a1 a2 */
function lowpass(fc: number, fs: number): [number, number, number, number, number] {
  const w0 = (2 * Math.PI * fc) / fs, al = Math.sin(w0) / Math.SQRT2, cw = Math.cos(w0), a0 = 1 + al;
  const b0 = (1 - cw) / 2 / a0;
  return [b0, (1 - cw) / a0, b0, (-2 * cw) / a0, (1 - al) / a0];
}

/** Zero-phase low-pass (forward then backward, each started at rest on its first value) of n
 *  values at x[o], x[o + stride], …, in place. */
function filtfilt(x: Float64Array, o: number, stride: number, n: number, k: [number, number, number, number, number]): void {
  const [b0, b1, b2, a1, a2] = k;
  for (const dir of [1, -1]) {
    const start = dir > 0 ? 0 : n - 1;
    let x1 = x[o + start * stride], x2 = x1, y1 = x1, y2 = x1;
    for (let j = 0; j < n; j++) {
      const i = o + (dir > 0 ? j : n - 1 - j) * stride;
      const v = b0 * x[i] + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
      x2 = x1;
      x1 = x[i];
      y2 = y1;
      y1 = v;
      x[i] = v;
    }
  }
}

/**
 * The accelerometers' readings at the track's rate: each site's acceleration (the second
 * difference of its path in the world, with the head's sway about `pivot`), with gravity, on the
 * sensor's own axes (twisted, turned and rolled as `pose` says, then turned with the head).
 *
 * `smooth` (Hz, 0: off) low-passes the paths (zero phase) before they are differentiated. The
 * engine's articulators are tuned for the sound: a gesture's target arrives almost at once, so
 * each movement starts with a step of acceleration (about 40 % of the energy above 15 Hz, peaks
 * over 1 g), where measured articulator movement has little above 10–15 Hz.
 */
export function signals(kin: Kinematics, rig: SensorRig, sway: HeadSway, pivot: V3, smooth = 0): Signals {
  const { n, nS } = kin;
  const dt = 1 / kin.fs;
  const { W, angs, twists, rolls, H } = paths(kin, sway, pivot, smooth);
  const f = new Float32Array(n * nS * 3), lin = new Float32Array(n * nS * 3);
  for (let i = 0; i < n; i++) {
    const i0 = Math.max(1, Math.min(n - 2, i));
    for (let s = 0; s < nS; s++) {
      const o = (i * nS + s) * 3;
      const a: V3 = [0, 0, 0];
      if (n >= 3) {
        for (let c = 0; c < 3; c++) {
          const q = (j: number) => W[(j * nS + s) * 3 + c];
          a[c] = (q(i0 + 1) - 2 * q(i0) + q(i0 - 1)) / (dt * dt);
        }
      }
      // the sensor's axes now: its twist about its rest X, its turn about z, its roll about x, then the head's sway
      const an = angs[i * nS + s], cs = Math.cos(an), sn = Math.sin(an);
      const ro = rolls[i * nS + s], cr = Math.cos(ro), sr = Math.sin(ro);
      const R = H[i];
      const axes = twisted(rig.sites[s].axes, twists[i * nS + s]).map((v) => {
        const t: V3 = [v[0] * cs - v[1] * sn, v[0] * sn + v[1] * cs, v[2]];
        const r: V3 = [t[0], t[1] * cr - t[2] * sr, t[1] * sr + t[2] * cr];
        return [R[0] * r[0] + R[1] * r[1] + R[2] * r[2], R[3] * r[0] + R[4] * r[1] + R[5] * r[2], R[6] * r[0] + R[7] * r[1] + R[8] * r[2]] as V3;
      });
      const sf: V3 = [a[0], a[1] + G, a[2]];
      for (let c = 0; c < 3; c++) {
        f[o + c] = dot(axes[c], sf) / G;
        lin[o + c] = dot(axes[c], a) / G;
      }
    }
  }
  return { fs: kin.fs, n, nS, times: kin.times, f, lin };
}

/**
 * The sites' paths as `signals` differentiates them: positions in metres in the world (the head's
 * sway about `pivot` applied; n × S × 3), each site's turn, twist and roll (n × S each) and the
 * head's rotation per frame; positions and angles low-passed (zero phase) at `smooth` Hz (0: as
 * they are).
 */
export function paths(
  kin: Kinematics,
  sway: HeadSway,
  pivot: V3,
  smooth = 0,
): { W: Float64Array; angs: Float64Array; twists: Float64Array; rolls: Float64Array; H: number[][] } {
  const { n, nS } = kin;
  // world positions in metres
  const W = new Float64Array(n * nS * 3);
  const H: number[][] = [];
  for (let i = 0; i < n; i++) {
    const R = swayAt(sway, kin.times[i]);
    H.push(R);
    for (let s = 0; s < nS; s++) {
      const o = (i * nS + s) * 3;
      const p = [kin.pos[o] - pivot[0], kin.pos[o + 1] - pivot[1], kin.pos[o + 2] - pivot[2]];
      for (let c = 0; c < 3; c++) W[o + c] = (R[3 * c] * p[0] + R[3 * c + 1] * p[1] + R[3 * c + 2] * p[2] + pivot[c]) * 0.01;
    }
  }
  const angs = Float64Array.from(kin.ang);
  const twists = Float64Array.from(kin.twist);
  const rolls = Float64Array.from(kin.roll);
  if (smooth > 0 && n > 8) {
    const k = lowpass(Math.min(smooth, 0.45 * kin.fs), kin.fs);
    for (let c = 0; c < nS * 3; c++) filtfilt(W, c, nS * 3, n, k);
    for (let s = 0; s < nS; s++) {
      filtfilt(angs, s, nS, n, k);
      filtfilt(twists, s, nS, n, k);
      filtfilt(rolls, s, nS, n, k);
    }
  }
  return { W, angs, twists, rolls, H };
}

// ------------------------------------------------------------------ the sensor itself

export interface SensorSpec {
  /** output rate (Hz) */
  fs: number;
  /** anti-aliasing low-pass corner (Hz, 2nd-order Butterworth; held under 0.45 of the output rate) */
  cutoff: number;
  /** white noise density (µg/√Hz) */
  noise: number;
  /** each axis's fixed offset is drawn from ±bias (mg) */
  bias: number;
  /** gravity in the readings (false: the acceleration alone) */
  gravity: boolean;
  seed: number;
}

export const DEFAULT_SPEC: Readonly<SensorSpec> = { fs: 250, cutoff: 100, noise: 150, bias: 0, gravity: true, seed: 1 };

export interface Output {
  fs: number;
  n: number;
  nS: number;
  /** sample times (s, voice clock) */
  t: Float64Array;
  /** n × S × 3, g */
  data: Float32Array;
}

/** The readings as a real accelerometer would give them: low-passed, resampled, offset and noisy. */
export function sample(sig: Signals, spec: SensorSpec): Output {
  const src = spec.gravity ? sig.f : sig.lin;
  const { n, nS } = sig;
  const nc = nS * 3;
  // the sensor's own anti-aliasing filter: causal, started at rest on the first value
  const fc = Math.max(0.5, Math.min(spec.cutoff, 0.45 * spec.fs, 0.45 * sig.fs));
  const [b0, b1, b2, a1, a2] = lowpass(fc, sig.fs);
  const y = new Float64Array(n * nc);
  for (let c = 0; c < nc; c++) {
    let x1 = src[c], x2 = src[c], y1 = src[c], y2 = src[c];
    for (let i = 0; i < n; i++) {
      const x = src[i * nc + c];
      const v = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
      x2 = x1;
      x1 = x;
      y2 = y1;
      y1 = v;
      y[i * nc + c] = v;
    }
  }
  // resample (linear) at the output rate over the track's time span
  const t0 = sig.times[0], t1 = sig.times[n - 1];
  const m = Math.max(1, Math.floor((t1 - t0) * spec.fs) + 1);
  const t = new Float64Array(m), data = new Float32Array(m * nc);
  const r = rng(spec.seed);
  const gauss = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
  const sigma = spec.noise * 1e-6 * Math.sqrt(spec.fs / 2);
  const bias = Array.from({ length: nc }, () => (2 * r() - 1) * spec.bias * 1e-3);
  for (let k = 0; k < m; k++) {
    const tk = t0 + k / spec.fs;
    t[k] = tk;
    const u = (tk - t0) * sig.fs;
    const i = Math.max(0, Math.min(n - 2, Math.floor(u))), w = Math.min(1, Math.max(0, u - i));
    for (let c = 0; c < nc; c++) data[k * nc + c] = y[i * nc + c] * (1 - w) + y[(i + 1) * nc + c] * w + bias[c] + sigma * gauss();
  }
  return { fs: spec.fs, n: m, nS, t, data };
}
