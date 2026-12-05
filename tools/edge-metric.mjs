// Dev tool: criterion 4 (arm edge over the bag) against the reference arm masks.
// Usage: node tools/edge-metric.mjs <renderDir>... tests/fixtures/arm-ref [--offx N]
//   renderDir: an offline render made with MATTE=1 (matte_<t>.png: R = arm alpha over
//   the bag, G = bag footprint). --offx: x offset of the render inside the 1920x1080
//   reference frame (656 for the 9:16 phone crop).
// Per reference time (refs.json), inside the bag footprint (eroded 3 px so the
// footprint's own outline does not count):
//   edge distance: symmetric distance (px) between our 0.5 iso-edge and the
//   reference arm edge (union of both arms); mean and p95;
//   pasted: pixels with our alpha > 0.5 where the reference has no arm, / footprint area;
//   missed: reference arm pixels we leave uncovered, / footprint area (for information).
// Pass: mean <= 2 px, p95 <= 4 px, pasted <= 0.5 %.
import fs from 'node:fs';
import path from 'node:path';
import { PNG } from 'pngjs';

const args = process.argv.slice(2);
let offx = 0;
const dirs = [];
for (let k = 0; k < args.length; k++) {
  if (args[k] === '--offx') offx = +args[++k];
  else dirs.push(args[k]);
}
const refDir = dirs.find((d) => fs.existsSync(path.join(d, 'refs.json')));
const renderDirs = dirs.filter((d) => d !== refDir);
if (!refDir || !renderDirs.length) {
  console.error('usage: edge-metric.mjs <renderDir>... <refDir> [--offx N]');
  process.exit(2);
}
const refs = JSON.parse(fs.readFileSync(path.join(refDir, 'refs.json'), 'utf8'));
const read = (f) => PNG.sync.read(fs.readFileSync(f));
const CAP = 50; // distance (px) counted for an edge with nothing to match

function findMatte(t) {
  for (const d of renderDirs) {
    for (const f of fs.readdirSync(d)) {
      const m = /^matte_([\d.]+)\.png$/.exec(f);
      if (m && Math.abs(+m[1] - t) < 0.05) return path.join(d, f);
    }
  }
  return null;
}

function edgesOf(bin, inside, w, h, x0, y0, x1, y1) {
  const out = [];
  for (let y = Math.max(1, y0); y < Math.min(h - 1, y1); y++)
    for (let x = Math.max(1, x0); x < Math.min(w - 1, x1); x++) {
      const i = y * w + x;
      if (!inside[i]) continue;
      const v = bin[i];
      if (v !== bin[i + 1] || v !== bin[i - 1] || v !== bin[i + w] || v !== bin[i - w]) if (v) out.push(x, y);
    }
  return out; // boundary pixels on the arm side
}

function nearest(from, to) {
  const d = [];
  for (let a = 0; a < from.length; a += 2) {
    let best = CAP * CAP;
    for (let b = 0; b < to.length; b += 2) {
      const dx = from[a] - to[b], dy = from[a + 1] - to[b + 1];
      const e = dx * dx + dy * dy;
      if (e < best) best = e;
    }
    d.push(Math.sqrt(best));
  }
  return d;
}

const all = [];
let pastedSum = 0, missedSum = 0, frames = 0, worstPasted = 0;
for (const r of refs) {
  const file = findMatte(r.t);
  if (!file) {
    console.log(`t=${r.t}: no matte frame`);
    continue;
  }
  const ref = read(path.join(refDir, `${r.t.toFixed(1)}.png`));
  const ours = read(file);
  const W = ref.width, H = ref.height;
  const n = W * H;
  const arm = new Uint8Array(n), refArm = new Uint8Array(n), foot = new Uint8Array(n);
  for (let y = 0; y < ours.height; y++)
    for (let x = 0; x < ours.width; x++) {
      const X = x + offx;
      if (X < 0 || X >= W || y >= H) continue;
      const o = (y * ours.width + x) * 4;
      arm[y * W + X] = ours.data[o] > 127 ? 1 : 0;
      foot[y * W + X] = ours.data[o + 1] > 127 ? 1 : 0;
    }
  for (let i = 0; i < n; i++) refArm[i] = ref.data[i * 4] > 127 || ref.data[i * 4 + 1] > 127 ? 1 : 0;
  // erode the footprint 3 px
  let inside = foot;
  for (let k = 0; k < 3; k++) {
    const e = new Uint8Array(n);
    for (let y = 1; y < H - 1; y++)
      for (let x = 1; x < W - 1; x++) {
        const i = y * W + x;
        e[i] = inside[i] && inside[i - 1] && inside[i + 1] && inside[i - W] && inside[i + W] ? 1 : 0;
      }
    inside = e;
  }
  let x0 = W, y0 = H, x1 = 0, y1 = 0, area = 0, pasted = 0, missed = 0;
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      if (!inside[i]) continue;
      area++;
      if (arm[i] && !refArm[i]) pasted++;
      if (!arm[i] && refArm[i]) missed++;
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
      if (y < y0) y0 = y;
      if (y > y1) y1 = y;
    }
  if (!area) {
    console.log(`t=${r.t}: bag not drawn`);
    continue;
  }
  const eo = edgesOf(arm, inside, W, H, x0, y0, x1 + 1, y1 + 1);
  const er = edgesOf(refArm, inside, W, H, x0, y0, x1 + 1, y1 + 1);
  const d = [...nearest(eo, er), ...nearest(er, eo)];
  d.sort((a, b) => a - b);
  const mean = d.length ? d.reduce((a, b) => a + b, 0) / d.length : 0;
  const p95 = d.length ? d[Math.floor(0.95 * (d.length - 1))] : 0;
  all.push(...d);
  frames++;
  pastedSum += pasted / area;
  missedSum += missed / area;
  worstPasted = Math.max(worstPasted, pasted / area);
  console.log(`t=${r.t} ${r.carry.padEnd(9)} edge mean ${mean.toFixed(2)} p95 ${p95.toFixed(1)} px (${eo.length / 2} ours / ${er.length / 2} ref edge px) · pasted ${((100 * pasted) / area).toFixed(2)}% · missed ${((100 * missed) / area).toFixed(2)}%`);
}
all.sort((a, b) => a - b);
const mean = all.length ? all.reduce((a, b) => a + b, 0) / all.length : NaN;
const p95 = all.length ? all[Math.floor(0.95 * (all.length - 1))] : NaN;
const pasted = frames ? (100 * pastedSum) / frames : NaN;
const ok = frames >= 12 && mean <= 2 && p95 <= 4 && pasted <= 0.5;
console.log(`criterion 4 (edge): ${ok ? 'PASS' : 'FAIL'} ${frames} frames · mean ${mean.toFixed(2)} px · p95 ${p95.toFixed(1)} px · pasted ${pasted.toFixed(2)}% (worst ${(100 * worstPasted).toFixed(2)}%) · missed ${frames ? ((100 * missedSum) / frames).toFixed(2) : '-'}%`);
process.exit(ok ? 0 : 1);
