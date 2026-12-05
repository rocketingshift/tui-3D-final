// Dev tool: checks the bag anchor on an offline render's track.json (tools/offline-render.mjs).
//   Criterion 1: the bag sits on the chosen side of the person in every tracked frame
//                (frames where the hips overlap in the picture are skipped).
//   Criterion 2: the bag's yaw follows the torso (±15°), and never jumps more than 30° between camera
//                frames (25 fps; a render at a lower rate is scaled to that).
// Usage: node tools/check-anchor.mjs <track.json>
import fs from 'node:fs';

const track = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const wrap = (d) => ((((d + 180) % 360) + 360) % 360) - 180;
let sideOk = 0, sideN = 0, skipped = 0;
const sideBad = [];
let yawBad = [];
let jumps = [];
let prev = null;
for (const f of track) {
  const chosen = f.side === 'left' ? f.hipL : f.hipR;
  const other = f.side === 'left' ? f.hipR : f.hipL;
  if (Math.abs(f.hipR.x - f.hipL.x) < 0.05 * f.ppm) skipped++;
  else {
    sideN++;
    const dC = Math.abs(f.bagTop.x - chosen.x), dO = Math.abs(f.bagTop.x - other.x);
    if (dC < dO) sideOk++;
    else sideBad.push(f.t);
  }
  if (f.bodyYawDeg != null) {
    // bag yaw (three.js) = -bodyYaw + outward
    const err = wrap(f.bagYawDeg - (-f.bodyYawDeg + f.outwardDeg));
    if (Math.abs(err) > 15) yawBad.push([f.t, +err.toFixed(1)]);
  }
  if (prev && f.i === prev.i + 1) {
    // Per camera frame (25 fps): a render at a lower rate covers more motion per step.
    const d = Math.abs(wrap(f.bagYawDeg - prev.bagYawDeg)) * (0.04 / Math.max(0.04, f.t - prev.t));
    if (d > 30) jumps.push([f.t, +d.toFixed(1)]);
  }
  prev = f;
}
const c1 = sideN > 0 && sideOk === sideN;
const c2 = yawBad.length === 0 && jumps.length === 0;
console.log(`criterion 1 (side): ${c1 ? 'PASS' : 'FAIL'} ${sideOk}/${sideN} frames on the chosen side, ${skipped} skipped (hips overlap)${sideBad.length ? ' bad t=' + sideBad.slice(0, 20).join(',') : ''}`);
console.log(`criterion 2 (yaw): ${c2 ? 'PASS' : 'FAIL'} off by >15°: ${yawBad.length}${yawBad.length ? ' ' + JSON.stringify(yawBad.slice(0, 10)) : ''} · jumps >30°: ${jumps.length}${jumps.length ? ' ' + JSON.stringify(jumps.slice(0, 10)) : ''}`);
process.exit(c1 && c2 ? 0 : 1);
