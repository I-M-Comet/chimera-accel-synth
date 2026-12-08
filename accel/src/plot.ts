/**
 * The accelerometers' traces: one row per sensor (X, Y and Z of its own axes), the phones along
 * the top, a playhead, and click or drag to seek. The traces are drawn once into a layer of their
 * own; each frame only copies it and adds the playhead.
 */
import type { Output, SensorSite } from "./sensors.ts";
import type { PlannedSegment } from "../../src/wasm/types.ts";

export const AXIS_COLORS = ["#ff6b6b", "#7ee787", "#4fb6f2"] as const;
const LABEL_W = 132;
const TOP = 26;
const BOTTOM = 22;

export interface PlotData {
  out: Output;
  sites: readonly SensorSite[];
  segments: readonly PlannedSegment[];
  /** subtract each channel's mean (gravity's share) so the movement shows */
  removeMean: boolean;
  /** one scale for the five face sensors (the reference keeps its own) */
  shared: boolean;
}

export class Plot {
  private readonly ctx: CanvasRenderingContext2D;
  private readonly layer = document.createElement("canvas");
  private data: PlotData | null = null;
  private w = 1;
  private h = 1;
  private dpr = 1;
  private dirty = true;
  private t0 = 0;
  private t1 = 1;
  /** each channel's mean (subtracted when removeMean) */
  private means: Float64Array = new Float64Array(0);
  onSeek: (t: number) => void = () => {};

  constructor(private readonly canvas: HTMLCanvasElement) {
    this.ctx = canvas.getContext("2d")!;
    new ResizeObserver(() => (this.dirty = true)).observe(canvas);
    let dragging = false;
    const seek = (e: PointerEvent) => {
      const b = canvas.getBoundingClientRect();
      const x = e.clientX - b.left;
      if (!this.data) return;
      const u = (x - LABEL_W) / Math.max(1, this.w - LABEL_W - 8);
      this.onSeek(this.t0 + Math.max(0, Math.min(1, u)) * (this.t1 - this.t0));
    };
    canvas.addEventListener("pointerdown", (e) => {
      dragging = true;
      canvas.setPointerCapture(e.pointerId);
      seek(e);
    });
    canvas.addEventListener("pointermove", (e) => dragging && seek(e));
    canvas.addEventListener("pointerup", () => (dragging = false));
  }

  set(d: PlotData): void {
    this.data = d;
    const { out } = d;
    this.t0 = out.t[0];
    this.t1 = out.t[out.n - 1];
    const nc = out.nS * 3;
    this.means = new Float64Array(nc);
    for (let i = 0; i < out.n; i++) for (let c = 0; c < nc; c++) this.means[c] += out.data[i * nc + c] / out.n;
    this.dirty = true;
  }

  private rowH(): number {
    const n = this.data ? this.data.sites.length : 6;
    return (this.h - TOP - BOTTOM) / n;
  }

  private x(t: number): number {
    return LABEL_W + ((t - this.t0) / Math.max(1e-9, this.t1 - this.t0)) * (this.w - LABEL_W - 8);
  }

  /** the value plotted for sample i, channel c */
  private v(i: number, c: number): number {
    const d = this.data!;
    const nc = d.out.nS * 3;
    return d.out.data[i * nc + c] - (d.removeMean ? this.means[c] : 0);
  }

  private redraw(): void {
    const b = this.canvas.getBoundingClientRect();
    this.dpr = Math.min(2, window.devicePixelRatio || 1);
    this.w = Math.max(1, b.width);
    this.h = Math.max(1, b.height);
    for (const c of [this.canvas, this.layer]) {
      c.width = Math.round(this.w * this.dpr);
      c.height = Math.round(this.h * this.dpr);
    }
    const g = this.layer.getContext("2d")!;
    g.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    g.fillStyle = "#000";
    g.fillRect(0, 0, this.w, this.h);
    g.font = "12px ui-sans-serif, system-ui, sans-serif";
    g.textBaseline = "middle";
    const d = this.data;
    if (!d) {
      g.fillStyle = "#8fb8d8";
      g.fillText("문장을 입력하고 [생성]을 누르세요.", LABEL_W, this.h / 2);
      this.dirty = false;
      return;
    }
    const { out, sites, segments } = d;
    const rh = this.rowH();
    // phones along the top, and their boundaries through every row
    g.strokeStyle = "#16324a";
    g.lineWidth = 1;
    for (const s of segments) {
      const xa = this.x(s.t0), xb = this.x(s.t1);
      if (xb < LABEL_W || xa > this.w) continue;
      g.beginPath();
      g.moveTo(Math.round(xa) + 0.5, TOP - 6);
      g.lineTo(Math.round(xa) + 0.5, this.h - BOTTOM);
      g.stroke();
      g.fillStyle = "#cfe8ff";
      g.textAlign = "center";
      g.fillText(s.ipa, (xa + xb) / 2, TOP / 2);
    }
    g.textAlign = "left";
    // scales: each row's largest excursion
    const amp = sites.map((_, s) => {
      let m = 0;
      for (let i = 0; i < out.n; i++) for (let c = 0; c < 3; c++) m = Math.max(m, Math.abs(this.v(i, s * 3 + c)));
      return Math.max(0.005, m * 1.1);
    });
    if (d.shared) {
      const m = Math.max(...amp.slice(0, 5));
      for (let s = 0; s < Math.min(5, amp.length); s++) amp[s] = m;
    }
    for (let s = 0; s < sites.length; s++) {
      const y0 = TOP + s * rh, ym = y0 + rh / 2, sc = (rh / 2 - 4) / amp[s];
      g.fillStyle = s % 2 ? "#03080d" : "#000";
      g.fillRect(LABEL_W, y0, this.w - LABEL_W, rh);
      g.strokeStyle = "#1c3b55";
      g.beginPath();
      g.moveTo(LABEL_W, Math.round(ym) + 0.5);
      g.lineTo(this.w - 8, Math.round(ym) + 0.5);
      g.stroke();
      // the label: tag, name, scale
      g.fillStyle = sites[s].color;
      g.font = "bold 13px ui-sans-serif, system-ui, sans-serif";
      g.fillText(sites[s].tag, 8, ym - 9);
      g.font = "12px ui-sans-serif, system-ui, sans-serif";
      g.fillStyle = "#cfe8ff";
      wrapText(g, sites[s].name, 22, ym - 9, LABEL_W - 28);
      g.fillStyle = "#8fb8d8";
      g.fillText(`±${fmtG(amp[s])}`, 22, ym + 11);
      // X, Y, Z
      const step = Math.max(1, Math.floor(out.n / ((this.w - LABEL_W) * 2)));
      for (let c = 0; c < 3; c++) {
        g.strokeStyle = AXIS_COLORS[c];
        g.globalAlpha = 0.9;
        g.lineWidth = 1.2;
        g.beginPath();
        for (let i = 0; i < out.n; i += step) {
          const px = this.x(out.t[i]), py = ym - this.v(i, s * 3 + c) * sc;
          if (i === 0) g.moveTo(px, py);
          else g.lineTo(px, py);
        }
        g.stroke();
      }
      g.globalAlpha = 1;
    }
    // time axis
    g.fillStyle = "#8fb8d8";
    g.strokeStyle = "#1c3b55";
    const span = this.t1 - this.t0, tick = span > 6 ? 1 : span > 2.5 ? 0.5 : 0.25;
    for (let t = Math.ceil(this.t0 / tick) * tick; t <= this.t1 + 1e-9; t += tick) {
      const px = this.x(t);
      g.beginPath();
      g.moveTo(px, this.h - BOTTOM);
      g.lineTo(px, this.h - BOTTOM + 4);
      g.stroke();
      g.textAlign = "center";
      g.fillText(`${t.toFixed(2)} s`, px, this.h - BOTTOM / 2 + 2);
    }
    g.textAlign = "left";
    this.dirty = false;
  }

  /** Draw the traces and the playhead at time t. */
  draw(t: number): void {
    const b = this.canvas.getBoundingClientRect();
    if (this.dirty || Math.abs(b.width - this.w) > 0.5 || Math.abs(b.height - this.h) > 0.5) this.redraw();
    const g = this.ctx;
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.drawImage(this.layer, 0, 0);
    if (!this.data) return;
    g.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    const px = this.x(Math.max(this.t0, Math.min(this.t1, t)));
    g.strokeStyle = "#ffffff";
    g.globalAlpha = 0.85;
    g.lineWidth = 1;
    g.beginPath();
    g.moveTo(px, TOP - 6);
    g.lineTo(px, this.h - BOTTOM);
    g.stroke();
    g.globalAlpha = 1;
  }
}

export function fmtG(v: number): string {
  return Math.abs(v) >= 1 ? `${v.toFixed(2)} g` : `${(v * 1000).toFixed(0)} mg`;
}

function wrapText(g: CanvasRenderingContext2D, text: string, x: number, y: number, max: number): void {
  if (g.measureText(text).width <= max) {
    g.fillText(text, x, y);
    return;
  }
  let s = text;
  while (s.length > 1 && g.measureText(s + "…").width > max) s = s.slice(0, -1);
  g.fillText(s + "…", x, y);
}
