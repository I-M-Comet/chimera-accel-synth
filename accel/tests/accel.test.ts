/**
 * The virtual skin accelerometers (accel/src/): the sites sit on the skin of the left side, a still
 * head reads 1 g, the bone-mounted sensor's acceleration is the jaw's rotation's, and a rendered
 * utterance gives finite readings of a plausible size.
 */
import { beforeAll, describe, expect, test } from "bun:test";
import { initEngine, wasmModule } from "../../tests/harness.ts";
import CURVE from "../src/articCurvePeople.generated.json";
import FILTER from "../src/articFilterPeople.generated.json";
import type { CurveTilt } from "../src/sensors.ts";

type M = {
  S: typeof import("../src/sensors.ts");
  Y: typeof import("../src/synth.ts");
  A: typeof import("../../src/ui/analysis.ts");
  H: typeof import("../../src/ui/render/anatomy3d.ts");
  P: typeof import("../../src/ui/render/profile.ts");
  E: typeof import("../../src/wasm/engine.ts");
};
let M: M;

beforeAll(async () => {
  await initEngine();
  M = {
    S: await import("../src/sensors.ts"),
    Y: await import("../src/synth.ts"),
    A: await import("../../src/ui/analysis.ts"),
    H: await import("../../src/ui/render/anatomy3d.ts"),
    P: await import("../../src/ui/render/profile.ts"),
    E: await import("../../src/wasm/engine.ts"),
  };
});

const rigFor = (body = { female: 0, child: 0 }) => {
  const model = new M.A.VoiceModel(body, 48000);
  const head = new M.H.Anatomy3D();
  return { model, head, rig: new M.S.SensorRig(model, head) };
};

/** a track of n frames at fs whose articulation is `at(t)` */
function track(fs: number, n: number, at: (t: number) => Partial<Record<string, number>>) {
  const keys = M.E.ARTIC_KEYS;
  const artic = new Float32Array(n * keys.length), times = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    times[i] = i / fs;
    const a = { ...M.H.REST_ARTIC, ...at(i / fs) } as Record<string, number>;
    keys.forEach((k, j) => (artic[i * keys.length + j] = a[k]));
  }
  return { fs, n, nArtic: keys.length, artic, times };
}

describe("sites", () => {
  test("all six sit on the left side or the midline-left, with unit axes", () => {
    for (const b of [{ female: 0, child: 0 }, { female: 1, child: 0 }, { female: 0, child: 1 }]) {
      const { rig } = rigFor(b);
      expect(rig.sites.map((s) => s.id)).toEqual(["S1", "S2", "S3", "S4", "S5", "REF"]);
      for (const s of rig.sites) {
        expect(s.rest.every(Number.isFinite)).toBe(true);
        expect(s.rest[2]).toBeLessThan(-0.5);
        for (const v of s.axes) expect(Math.hypot(...v)).toBeCloseTo(1, 6);
        // right-handed: X × Y = Z
        const [X, Y, Z] = s.axes;
        const c = [X[1] * Y[2] - X[2] * Y[1], X[2] * Y[0] - X[0] * Y[2], X[0] * Y[1] - X[1] * Y[0]];
        c.forEach((v, i) => expect(v).toBeCloseTo(Z[i], 6));
      }
      const [s1, s2, s3, s4, s5] = rig.sites;
      // top to bottom: above the lip, the corner, below the lip, under the chin
      expect(s1.rest[1]).toBeGreaterThan(s2.rest[1]);
      expect(s2.rest[1]).toBeGreaterThan(s3.rest[1]);
      expect(s3.rest[1]).toBeGreaterThan(s5.rest[1]);
      // the corner sensor is further out than the midline ones, the jaw's border further still
      expect(s2.rest[2]).toBeLessThan(s1.rest[2]);
      expect(s4.rest[2]).toBeLessThan(s2.rest[2]);
      // the skin under the chin faces down; the lip sensors face forward
      expect(s5.axes[2][1]).toBeLessThan(-0.7);
      expect(s1.axes[2][0]).toBeGreaterThan(0.7);
      expect(s3.axes[2][0]).toBeGreaterThan(0.5);
    }
  });
});

describe("the worn boards' axes", () => {
  // each sensor's mean reading at rest in the recordings (data/hybrid_accel_5ch_emg_6ch: 5
  // participants × 700 word trials, the participants' means averaged), x, y, z in g
  const MEASURED: Record<string, [number, number, number]> = {
    S1: [-0.95, 0.01, 0.08],
    S2: [-0.89, 0.18, -0.32],
    S3: [-0.95, 0.12, -0.06],
    S4: [-0.73, 0.41, -0.51],
    S5: [-0.02, 0.3, -0.9],
  };

  test("read gravity at rest as the recordings do", () => {
    for (const b of [{ female: 0, child: 0 }, { female: 1, child: 0 }]) {
      const { rig } = rigFor(b);
      for (const s of rig.sites.slice(0, 5)) {
        // at rest a board reads +1 g straight up: each axis's up component
        const r = s.axes.map((v) => v[1]);
        const m = MEASURED[s.id];
        const cos = (r[0] * m[0] + r[1] * m[1] + r[2] * m[2]) / Math.hypot(...m);
        expect((Math.acos(Math.min(1, cos)) * 180) / Math.PI).toBeLessThan(25);
      }
      const [s1, s2, s3, s4, s5] = rig.sites;
      // X down along the skin round the lips and on the jaw; Z out of the skin (down) under the chin
      for (const s of [s1, s2, s3, s4]) expect(s.axes[0][1]).toBeLessThan(-0.7);
      expect(s5.axes[2][1]).toBeLessThan(-0.8);
      // Y towards the connector: it rises where the skin faces down and to the left
      expect(s4.axes[1][1]).toBeGreaterThan(0.1);
      expect(s5.axes[1][1]).toBeGreaterThan(0.1);
      // and points to the participant's left on the face
      for (const s of [s1, s2, s3, s5]) expect(s.axes[1][2]).toBeLessThan(-0.5);
    }
  });
});

describe("readings", () => {
  test("a still head reads 1 g on every sensor, and no acceleration", () => {
    const { rig, head, model } = rigFor();
    const tr = track(750, 60, () => ({}));
    const kin = M.S.kinematics(tr, rig, M.A.VoiceModel.articFromArray);
    const p = head.pivot(model);
    const sig = M.S.signals(kin, rig, { deg: 0, seed: 1 }, [p.x, p.y, p.z]);
    for (let i = 0; i < sig.n; i++)
      for (let s = 0; s < sig.nS; s++) {
        const o = (i * sig.nS + s) * 3;
        expect(Math.hypot(sig.f[o], sig.f[o + 1], sig.f[o + 2])).toBeCloseTo(1, 6);
        expect(Math.hypot(sig.lin[o], sig.lin[o + 1], sig.lin[o + 2])).toBeLessThan(1e-6);
      }
  });

  test("the lips turn and twist sensors 1–3 as LIP_TILT says, and lipTilt 0 leaves the jaw's turn alone", () => {
    const { rig, head, model } = rigFor();
    rig.coupling.articTilt = 0; // LIP_TILT alone (ARTIC_TILT: the next test)
    const R = M.H.REST_ARTIC, L = M.S.LIP_TILT, deg = Math.PI / 180;
    const pos = new Float64Array(18), ang = new Float64Array(6), tw = new Float64Array(6);
    const lips = { lipWidth: R.lipWidth + 0.5, lipProt: R.lipProt + 0.4 };
    rig.pose({ ...R, ...lips }, pos, ang, undefined, tw);
    expect(ang[0]).toBeCloseTo(L.S1.turn!.lipProt! * 0.4 * deg, 9);
    expect(tw[1]).toBeCloseTo((L.S2.twist!.lipProt! * 0.4 + L.S2.twist!.lipWidth! * 0.5) * deg, 9);
    expect(ang[2]).toBeCloseTo(L.S3.turn!.lipWidth! * 0.5 * deg, 9);
    for (const s of [3, 4, 5]) expect(tw[s]).toBe(0);

    // held still with the lips spread: sensor 2 still reads 1 g, its gravity turned about its X by the twist
    const p = head.pivot(model);
    const still = (at: Partial<Record<string, number>>) => {
      const sig = M.S.signals(M.S.kinematics(track(750, 30, () => at), rig, M.A.VoiceModel.articFromArray), rig, { deg: 0, seed: 1 }, [p.x, p.y, p.z]);
      const o = (15 * sig.nS + 1) * 3;
      return [sig.f[o], sig.f[o + 1], sig.f[o + 2]];
    };
    const [x0, y0, z0] = still({}), [x1, y1, z1] = still(lips);
    const c = Math.cos(tw[1]), s = Math.sin(tw[1]);
    expect(Math.hypot(x1, y1, z1)).toBeCloseTo(1, 5);
    expect(x1).toBeCloseTo(x0, 5);
    expect(y1).toBeCloseTo(c * y0 + s * z0, 5);
    expect(z1).toBeCloseTo(c * z0 - s * y0, 5);

    // lipTilt 0: as before the fit, the jaw's turn alone (sensor 3 takes all of it, sensor 1 none)
    rig.coupling.lipTilt = 0;
    rig.pose({ ...R, ...lips, jaw: 1 }, pos, ang, undefined, tw);
    expect(Math.abs(ang[0])).toBeLessThan(1e-12);
    expect(ang[2]).toBeCloseTo(M.P.jawAngle(model, 1), 12);
    for (let s = 0; s < 6; s++) expect(Math.abs(tw[s])).toBeLessThan(1e-12);
  });

  test("ARTIC_TILT rolls and turns sensors 1–5 with the 12 articulators from NEUTRAL, and articTilt 0 takes it away", () => {
    const { rig, head, model } = rigFor();
    const N = M.E.NEUTRAL, T = M.S.ARTIC_TILT, deg = Math.PI / 180;
    const pos = new Float64Array(18), ang = new Float64Array(6), tw = new Float64Array(6), ro = new Float64Array(6);
    const ang0 = new Float64Array(6), tw0 = new Float64Array(6), ro0 = new Float64Array(6);
    // at NEUTRAL the fitted tilt is nothing
    rig.pose({ ...N }, pos, ang, undefined, tw, ro);
    for (let s = 0; s < 6; s++) expect(Math.abs(ro[s])).toBeLessThan(1e-12);
    // the tongue moved (nothing else in the model turns with it): the turn and roll are the table's
    const moved = { ...N, tbX: N.tbX + 0.5, root: N.root + 0.3 };
    rig.pose(moved, pos, ang, undefined, tw, ro);
    rig.coupling.articTilt = 0;
    rig.pose(moved, pos, ang0, undefined, tw0, ro0);
    rig.sites.forEach((site, s) => {
      const t = T[site.id as keyof typeof T];
      expect(ang[s] - ang0[s]).toBeCloseTo(t ? (t.z.tbX * 0.5 + t.z.root * 0.3) * deg : 0, 12);
      expect(ro[s]).toBeCloseTo(t ? (t.x.tbX * 0.5 + t.x.root * 0.3) * deg : 0, 12);
      expect(Math.abs(ro0[s])).toBe(0);
      expect(tw[s]).toBe(tw0[s]);
    });

    // held still there: each reading is gravity on the board's axes turned about z, then rolled about x
    rig.coupling.articTilt = 1;
    const p = head.pivot(model);
    const sig = M.S.signals(M.S.kinematics(track(750, 30, () => moved), rig, M.A.VoiceModel.articFromArray), rig, { deg: 0, seed: 1 }, [p.x, p.y, p.z]);
    for (const s of [0, 3, 4]) {
      const [X, Y, Z] = M.S.twisted(rig.sites[s].axes, tw[s]);
      const c = Math.cos(ang[s]), n = Math.sin(ang[s]), cr = Math.cos(ro[s]), sr = Math.sin(ro[s]);
      // the y component of Rx(roll)·Rz(turn)·v
      const up = (v: number[]) => cr * (v[0] * n + v[1] * c) - sr * v[2];
      const o = (15 * sig.nS + s) * 3;
      expect(sig.f[o]).toBeCloseTo(up(X), 6);
      expect(sig.f[o + 1]).toBeCloseTo(up(Y), 6);
      expect(sig.f[o + 2]).toBeCloseTo(up(Z), 6);
    }
  });

  test("tiltTable replaces ARTIC_TILT (one person's own fit, synth-batch --tilt-table)", () => {
    const { rig } = rigFor();
    const N = M.E.NEUTRAL, T = M.S.ARTIC_TILT, deg = Math.PI / 180;
    const pos = new Float64Array(18), ang = new Float64Array(6), ro = new Float64Array(6);
    const ang0 = new Float64Array(6), ro0 = new Float64Array(6);
    const moved = { ...N, jaw: N.jaw + 0.4, lipProt: N.lipProt + 0.3 };
    rig.coupling.articTilt = 0;
    rig.pose(moved, pos, ang0, undefined, undefined, ro0);
    rig.coupling.articTilt = 1;
    // a table of twice the shared gains: twice the shared tilt on top of the rest of the model
    const twice = (g: Record<string, number>) => Object.fromEntries(Object.entries(g).map(([k, v]) => [k, 2 * v]));
    rig.tiltTable = Object.fromEntries(Object.entries(T).map(([id, t]) => [id, { x: twice(t.x), z: twice(t.z) }])) as typeof T;
    rig.pose(moved, pos, ang, undefined, undefined, ro);
    rig.sites.forEach((site, s) => {
      const t = T[site.id as keyof typeof T];
      expect(ang[s] - ang0[s]).toBeCloseTo(t ? 2 * (t.z.jaw * 0.4 + t.z.lipProt * 0.3) * deg : 0, 12);
      expect(ro[s]).toBeCloseTo(t ? 2 * (t.x.jaw * 0.4 + t.x.lipProt * 0.3) * deg : 0, 12);
    });
  });

  test("ARTIC_TILT_PEOPLE (the page's choice of whose tilt) has every gain of every person, unlike the shared", () => {
    const P = M.S.ARTIC_TILT_PEOPLE, T = M.S.ARTIC_TILT;
    expect(Object.keys(P).sort()).toEqual(["HHJ", "JJH", "LJSA", "LTG", "SMC"]);
    for (const own of Object.values(P)) {
      for (const id of ["S1", "S2", "S3", "S4", "S5"] as const)
        for (const ax of ["x", "z"] as const) for (const a of M.S.TILT_ARTICS) expect(Number.isFinite(own[id][ax][a])).toBe(true);
      expect(own).not.toEqual(T);
    }
  });

  test("shiftScale scales sensors 1–5's own movement from rest per head axis as SHIFT_SCALE says, and 0 leaves it", () => {
    const { rig } = rigFor();
    const N = M.E.NEUTRAL, K = M.S.SHIFT_SCALE;
    const moved = { ...N, jaw: N.jaw + 0.4, lipProt: N.lipProt + 0.3, lipWidth: N.lipWidth + 0.2, tbY: N.tbY + 0.5 };
    const at = (w: number) => {
      rig.coupling.shiftScale = w;
      const pos = new Float64Array(18), ang = new Float64Array(6);
      rig.pose(moved, pos, ang);
      return { pos, ang };
    };
    expect(rig.coupling.shiftScale).toBe(0);
    const p0 = at(0), p1 = at(1), ph = at(0.5);
    rig.sites.forEach((site, s) => {
      const k = K[site.id as keyof typeof K];
      (["x", "y", "z"] as const).forEach((ax, c) => {
        const own = p0.pos[3 * s + c] - site.rest[c];
        expect(p1.pos[3 * s + c] - site.rest[c]).toBeCloseTo(k ? k[ax] * own : own, 12);
        expect(ph.pos[3 * s + c] - site.rest[c]).toBeCloseTo(k ? (1 + 0.5 * (k[ax] - 1)) * own : own, 12);
      });
      expect(p1.ang[s]).toBe(p0.ang[s]);
    });
    // the jaw moves sensors 3 and 4 up and down, and the fit keeps little of it
    for (const s of [2, 3]) expect(Math.abs(p0.pos[3 * s + 1] - rig.sites[s].rest[1])).toBeGreaterThan(0.05);
  });

  test("shiftTable adds one person's extra movement, mm per unit from NEUTRAL along the head's axes (synth-batch --shift-table)", () => {
    const { rig } = rigFor();
    const N = M.E.NEUTRAL;
    const zero = () => Object.fromEntries(M.S.TILT_ARTICS.map((k) => [k, 0])) as Record<(typeof M.S.TILT_ARTICS)[number], number>;
    const table = Object.fromEntries(["S1", "S2", "S3", "S4", "S5"].map((id) => [id, { x: zero(), y: zero(), z: zero() }])) as unknown as Record<
      "S1" | "S2" | "S3" | "S4" | "S5",
      { x: Record<string, number>; y: Record<string, number>; z: Record<string, number> }
    >;
    table.S3.y.jaw = 2;
    table.S5.x.tbX = -1;
    table.S2.z.lipWidth = 3;
    const moved = { ...N, jaw: N.jaw + 0.4, tbX: N.tbX + 0.5, lipWidth: N.lipWidth + 0.2 };
    const pos0 = new Float64Array(18), pos = new Float64Array(18), ang = new Float64Array(6);
    rig.pose(moved, pos0, ang);
    rig.shiftTable = table as unknown as typeof rig.shiftTable;
    rig.pose(moved, pos, ang);
    const want = new Float64Array(18);
    want[3 * 2 + 1] = 0.1 * 2 * 0.4;
    want[3 * 4] = 0.1 * -1 * 0.5;
    want[3 * 1 + 2] = 0.1 * 3 * 0.2;
    for (let i = 0; i < 18; i++) expect(pos[i] - pos0[i]).toBeCloseTo(want[i], 12);
    // at NEUTRAL the extra movement is nothing
    rig.pose({ ...N }, pos, ang);
    rig.shiftTable = null;
    rig.pose({ ...N }, pos0, ang);
    for (let i = 0; i < 18; i++) expect(pos[i]).toBeCloseTo(pos0[i], 12);
  });

  test("SHIFT_SCALE has every axis of every sensor, ARTIC_SHIFT_PEOPLE every gain of every person", () => {
    const K = M.S.SHIFT_SCALE, P = M.S.ARTIC_SHIFT_PEOPLE;
    for (const id of ["S1", "S2", "S3", "S4", "S5"] as const) for (const ax of ["x", "y", "z"] as const) expect(Number.isFinite(K[id][ax])).toBe(true);
    expect(Object.keys(P).sort()).toEqual(["HHJ", "JJH", "LJSA", "LTG", "SMC"]);
    for (const own of Object.values(P))
      for (const id of ["S1", "S2", "S3", "S4", "S5"] as const)
        for (const ax of ["x", "y", "z"] as const) for (const a of M.S.TILT_ARTICS) expect(Number.isFinite(own[id][ax][a])).toBe(true);
  });

  test("tiltCurve replaces the tilt table: straight-only curves tilt as the table, and nothing at NEUTRAL (synth-batch --curve-table)", () => {
    const { rig } = rigFor();
    const N = M.E.NEUTRAL, T = M.S.ARTIC_TILT;
    const pos = new Float64Array(18), ang = new Float64Array(6), ro = new Float64Array(6);
    const ang1 = new Float64Array(6), ro1 = new Float64Array(6);
    const moved = { ...N, jaw: N.jaw + 0.4, lipProt: N.lipProt + 0.3, tbY: N.tbY - 0.2 };
    rig.pose(moved, pos, ang1, undefined, undefined, ro1);
    // the shared gains as curves with no knots, over a table that would tilt otherwise
    const none = Object.fromEntries(M.S.TILT_ARTICS.map((k) => [k, [] as number[]])) as unknown as CurveTilt["knots"];
    const straight = (g: Record<string, number>) => Object.fromEntries(Object.entries(g).map(([k, v]) => [k, [v]]));
    rig.tiltCurve = {
      knots: none,
      scales: none,
      sensors: Object.fromEntries(Object.entries(T).map(([id, t]) => [id, { x: straight(t.x), z: straight(t.z) }])) as unknown as CurveTilt["sensors"],
    };
    rig.tiltTable = M.S.ARTIC_TILT_PEOPLE.HHJ;
    rig.pose(moved, pos, ang, undefined, undefined, ro);
    for (let s = 0; s < 6; s++) {
      expect(ang[s]).toBeCloseTo(ang1[s], 12);
      expect(ro[s]).toBeCloseTo(ro1[s], 12);
    }
    // a fitted curve: no tilt at NEUTRAL, and some away from it
    rig.tiltCurve = M.S.ARTIC_CURVE_PEOPLE.HHJ.tilt;
    rig.pose({ ...N }, pos, ang, undefined, undefined, ro);
    for (let s = 0; s < 5; s++) expect(Math.abs(ro[s])).toBeLessThan(1e-12);
    rig.pose(moved, pos, ang, undefined, undefined, ro);
    expect(Math.max(...[0, 1, 2, 3, 4].map((s) => Math.abs(ro[s])))).toBeGreaterThan(1e-4);
  });

  test("ARTIC_CURVE_PEOPLE: sensors.ts's curves give the fit's tilt (fit_shift_spline.py's check values)", () => {
    const P = M.S.ARTIC_CURVE_PEOPLE;
    expect(Object.keys(P).sort()).toEqual(["HHJ", "JJH", "LJSA", "LTG", "SMC"]);
    for (const own of Object.values(P))
      for (const id of ["S1", "S2", "S3", "S4", "S5"] as const)
        for (const a of M.S.TILT_ARTICS) {
          const nt = own.tilt.scales[a].length;
          expect(nt).toBe(Math.max(0, own.tilt.knots[a].length - 2));
          for (const ax of ["x", "z"] as const) expect(own.tilt.sensors[id][ax][a].length).toBe(1 + nt);
          for (const ax of ["x", "y", "z"] as const) expect(Number.isFinite(own.shift[id][ax][a])).toBe(true);
        }
    // somewhere curved: more than straight terms
    expect(M.S.TILT_ARTICS.some((a) => P.HHJ.tilt.knots[a].length > 2)).toBe(true);
    const ck = CURVE.check, curve = P[ck.subject].tilt;
    for (const [id, axes] of Object.entries(ck.sensors) as [keyof typeof curve.sensors, { x: number[]; z: number[] }][])
      for (const ax of ["x", "z"] as const)
        ck.articulations.forEach((a, i) => {
          const got = M.S.curveTilt(curve, curve.sensors[id][ax], a) - M.S.curveTilt(curve, curve.sensors[id][ax], ck.reference);
          expect(got).toBeCloseTo(axes[ax][i], 9);
        });
  });

  test("tiltFilter adds w·(a(t + lag) − NEUTRAL) to the tilt, the later articulation at a positive lag, the ends held (synth-batch --curve-table with a filter)", () => {
    const { rig } = rigFor();
    const fs = 750, n = 600, i0 = 300, dj = 0.3, N = M.E.NEUTRAL;
    const tr = track(fs, n, (t) => ({ ...N, jaw: N.jaw + (Math.round(t * fs) >= i0 ? dj : 0) }));
    const own = M.S.ARTIC_FILTER_PEOPLE.HHJ;
    rig.tiltCurve = own.tilt;
    const base = M.S.kinematics(tr, rig, M.A.VoiceModel.articFromArray);
    // only S1's turn with the jaw: the other sites and S1's roll stay as they were
    const w = own.filter.sensors.S1!.z.jaw!;
    rig.tiltFilter = { lagsMs: own.filter.lagsMs, sensors: { S1: { x: {}, z: { jaw: w } } } };
    const kin = M.S.kinematics(tr, rig, M.A.VoiceModel.articFromArray);
    const lags = own.filter.lagsMs.map((ms) => Math.round((ms / 1000) * fs)), nS = kin.nS;
    expect(Math.max(...lags)).toBeGreaterThan(0);
    for (const i of [0, 200, 240, 280, 295, 299, 300, 305, 320, 360, 599]) {
      let want = 0;
      lags.forEach((L, m) => {
        if (Math.max(0, Math.min(n - 1, i + L)) >= i0) want += w[m] * dj;
      });
      expect(kin.ang[i * nS] - base.ang[i * nS]).toBeCloseTo((rig.coupling.articTilt * want * Math.PI) / 180, 6);
      expect(kin.roll[i * nS]).toBe(base.roll[i * nS]);
      for (let s = 1; s < nS; s++) expect(kin.ang[i * nS + s]).toBe(base.ang[i * nS + s]);
    }
    // drawn between the frames as the readings have it, the filter's share included (the 3D view once drew pose() alone)
    const pos = new Float64Array(nS * 3), [ang, tw, ro] = [0, 1, 2].map(() => new Float64Array(nS));
    for (const [u, i, f] of [[310, 310, 0], [299.25, 299, 0.25], [-5, 0, 0], [n + 5, n - 2, 1]]) {
      M.S.poseAt(kin, tr.times[0] + u / fs, pos, ang, tw, ro);
      for (const [got, src, m] of [[pos, kin.pos, nS * 3], [ang, kin.ang, nS], [tw, kin.twist, nS], [ro, kin.roll, nS]] as const)
        for (let j = 0; j < m; j++) expect(got[j]).toBeCloseTo(src[i * m + j] * (1 - f) + src[(i + 1) * m + j] * f, 6);
    }
    M.S.poseAt(kin, tr.times[0] + 310 / fs, pos, ang, tw, ro);
    expect(Math.abs(ang[0] - base.ang[310 * nS])).toBeGreaterThan(1e-3);
    // before the step by more than the longest lag, and after it by more than the shortest: none, then all of it
    expect(kin.ang[0] - base.ang[0]).toBe(0);
    expect(kin.ang[(n - 1) * nS] - base.ang[(n - 1) * nS]).toBeCloseTo((rig.coupling.articTilt * w.reduce((a, b) => a + b, 0) * dj * Math.PI) / 180, 6);
  });

  test("ARTIC_FILTER_PEOPLE: lateral among the articulators, a weight per lag, and sensors.ts's curves give the fit's tilt (fit_filter.py's check values)", () => {
    const P = M.S.ARTIC_FILTER_PEOPLE;
    expect(Object.keys(P).sort()).toEqual(["HHJ", "JJH", "LJSA", "LTG", "SMC"]);
    expect(FILTER.articulators).toEqual([...M.S.TILT_ARTICS, "lateral"]);
    for (const own of Object.values(P)) {
      expect(own.filter.lagsMs.every(Number.isFinite)).toBe(true);
      for (const id of ["S1", "S2", "S3", "S4", "S5"] as const)
        for (const a of own.tilt.articulators!) {
          const nt = own.tilt.scales[a]!.length;
          expect(nt).toBe(Math.max(0, own.tilt.knots[a]!.length - 2));
          for (const ax of ["x", "z"] as const) {
            expect(own.tilt.sensors[id][ax][a]!.length).toBe(1 + nt);
            const f = own.filter.sensors[id]![ax][a]!;
            expect(f.length).toBe(own.filter.lagsMs.length);
            expect(f.every(Number.isFinite)).toBe(true);
          }
          for (const ax of ["x", "y", "z"] as const) expect(Number.isFinite(own.shift[id][ax][a])).toBe(true);
        }
    }
    const ck = FILTER.check, curve = P[ck.subject].tilt;
    for (const [id, axes] of Object.entries(ck.sensors) as [keyof typeof curve.sensors, { x: number[]; z: number[] }][])
      for (const ax of ["x", "z"] as const)
        ck.articulations.forEach((a, i) => {
          const got = M.S.curveTilt(curve, curve.sensors[id][ax], a) - M.S.curveTilt(curve, curve.sensors[id][ax], ck.reference);
          expect(got).toBeCloseTo(axes[ax][i], 9);
        });
  });

  test("the mandible sensor's acceleration is the jaw's rotation's", () => {
    const { rig, head, model } = rigFor();
    const fs = 750, f = 3, A = 0.5, J0 = 0.8;
    const tr = track(fs, 750, (t) => ({ jaw: J0 + A * Math.sin(2 * Math.PI * f * t) }));
    const kin = M.S.kinematics(tr, rig, M.A.VoiceModel.articFromArray);
    const p = head.pivot(model);
    const sig = M.S.signals(kin, rig, { deg: 0, seed: 1 }, [p.x, p.y, p.z]);
    // jawAngle is linear in the opening here: φ = c·jaw
    const c = M.P.jawAngle(model, 1) - M.P.jawAngle(model, 0);
    const C = rig.condyle, r0 = rig.sites[3].rest;
    const rx = (r0[0] - C.x) * 0.01, ry = (r0[1] - C.y) * 0.01;
    let worst = 0;
    for (let i = 5; i < sig.n - 5; i++) {
      const t = tr.times[i], w = 2 * Math.PI * f;
      const ph = c * (J0 + A * Math.sin(w * t)), d1 = c * A * w * Math.cos(w * t), d2 = -c * A * w * w * Math.sin(w * t);
      // a = R(φ)·(φ''·J·r − φ'²·r), J the quarter turn
      const ux = d2 * -ry - d1 * d1 * rx, uy = d2 * rx - d1 * d1 * ry;
      const ax = Math.cos(ph) * ux - Math.sin(ph) * uy, ay = Math.sin(ph) * ux + Math.cos(ph) * uy;
      const o = (i * sig.nS + 3) * 3;
      const got = Math.hypot(sig.lin[o], sig.lin[o + 1], sig.lin[o + 2]) * M.S.G;
      worst = Math.max(worst, Math.abs(got - Math.hypot(ax, ay)));
    }
    expect(worst).toBeLessThan(0.01); // m/s², against peaks of ~1.5
  });

  test("a spoken utterance gives finite readings of a plausible size", async () => {
    const { rig, head, model } = rigFor();
    const plan = M.E.planPhrases([{ segments: M.E.tokenizeIpa("ˈɑpɑ ˈibu ˈmama"), intonation: "statement", pause: 0.3 }], { body: { female: 0, child: 0 }, t0: 0.2, rate: 1, f0: 112 });
    const tr = await M.Y.render(wasmModule, plan, { body: { female: 0, child: 0 }, f0: 112 });
    expect(tr.fs).toBe(750);
    expect(tr.audio.some((v) => Math.abs(v) > 0.01)).toBe(true);
    const kin = M.S.kinematics(tr, rig, M.A.VoiceModel.articFromArray);
    const p = head.pivot(model);
    const sig = M.S.signals(kin, rig, { deg: 0, seed: 1 }, [p.x, p.y, p.z]);
    const out = M.S.sample(sig, { ...M.S.DEFAULT_SPEC, noise: 0 });
    expect(out.data.every(Number.isFinite)).toBe(true);
    const peak = (s: number) => {
      let m = 0;
      for (let i = 0; i < out.n; i++) {
        const o = (i * out.nS + s) * 3;
        m = Math.max(m, Math.hypot(out.data[o], out.data[o + 1], out.data[o + 2]) - 1);
      }
      return m;
    };
    // the jaw and lips move: tenths of a g at most, more than a thousandth
    for (const s of [0, 1, 2, 3, 4]) {
      expect(peak(s)).toBeGreaterThan(0.001);
      expect(peak(s)).toBeLessThan(3);
    }
    // the forehead moves only with the head, which is still
    expect(Math.abs(peak(5))).toBeLessThan(1e-4);
  });

  test("slow ramps slow the movements between phones of slow speech, pitch and breath kept", async () => {
    const body = { female: 0, child: 0 };
    const plan = M.E.planPhrases([{ segments: M.E.tokenizeIpa("ˈbɑbi ˈmama"), intonation: "statement", pause: 0.3 }], { body, t0: 0.2, rate: 0.5, f0: 112 });
    const slow = M.Y.slowRamps(plan, 0.5);
    expect(M.Y.slowRamps(plan, 1)).toBe(plan);
    let artic = 0;
    plan.gestures.forEach((g, i) => {
      const s = slow.gestures[i];
      expect([s.t0, s.t1]).toEqual([g.t0, g.t1]);
      const kept = g.targets.f0 !== undefined || g.targets.breath !== undefined;
      expect(s.rampIn).toBeCloseTo(kept ? g.rampIn : 2 * g.rampIn, 12);
      expect(s.rampOut).toBeCloseTo(kept ? g.rampOut : 2 * g.rampOut, 12);
      if (!kept) artic++;
    });
    expect(artic).toBeGreaterThan(3);
    // the tongue body's fastest move (vowel to vowel) is slower, its travel about the same; the
    // consonants' closures (strength 40 against a vowel's 1) switch the target as fast whatever the ramp
    const tongue = async (p: typeof plan) => {
      const tr = await M.Y.render(wasmModule, p, { body, f0: 112 });
      let v = 0, lo = Infinity, hi = -Infinity;
      for (let i = 1; i < tr.n; i++) {
        const a = tr.artic[i * tr.nArtic + 2], b = tr.artic[(i - 1) * tr.nArtic + 2]; // tbY
        v = Math.max(v, Math.abs(a - b) * tr.fs);
        lo = Math.min(lo, a);
        hi = Math.max(hi, a);
      }
      return { v, travel: hi - lo };
    };
    const [a, b] = [await tongue(plan), await tongue(slow)];
    expect(b.v).toBeLessThan(0.85 * a.v);
    expect(b.travel).toBeGreaterThan(0.8 * a.travel);
  });
});

describe("export", () => {
  test("the CSV has a column per sensor axis and labels each sample with its phone", async () => {
    const X = await import("../src/export.ts");
    const { rig } = rigFor();
    const nS = rig.sites.length, n = 5;
    const data = new Float32Array(n * nS * 3).map((_, i) => i / 1000);
    const out = { fs: 10, n, nS, t: Float64Array.from({ length: n }, (_, i) => i / 10), data };
    const segs = [
      { ipa: "a", t0: 0.1, t1: 0.25, kind: "vowel" },
      { ipa: "p", t0: 0.25, t1: 0.35, kind: "stop" },
    ];
    const lines = X.toCsv(out, rig.sites, segs).trim().split("\n");
    const head = lines[0].split(",");
    expect(head.length).toBe(2 + nS * 3);
    expect(head.slice(0, 5)).toEqual(["time_s", "phone", "S1_x_g", "S1_y_g", "S1_z_g"]);
    expect(head.at(-1)).toBe("REF_z_g");
    expect(lines.length).toBe(n + 1);
    expect(lines.slice(1).map((l) => l.split(",")[1])).toEqual(["", "a", "a", "p", ""]);
    const row2 = lines[2].split(",");
    expect(row2.length).toBe(head.length);
    expect(Number(row2[2])).toBeCloseTo(data[nS * 3], 6);
  });
});
