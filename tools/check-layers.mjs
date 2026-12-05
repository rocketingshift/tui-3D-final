// Dev tool: criterion 3 (layer order) on an offline render's track.json against hand labels.
// Only arms that overlap the bag in that frame are scored (the label says what the order
// should be IF they overlap). An arm counts as "front" when its forearm and hand are in front.
// Usage: node tools/check-layers.mjs <track.json> tests/fixtures/layer-labels.json
import fs from 'node:fs';

const track = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const labels = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
let ok = 0, n = 0;
const bad = [];
for (const lab of labels) {
  const f = track.find((x) => Math.abs(x.t - lab.t) < 0.05 && x.layer);
  if (!f || f.carry !== lab.carry || f.side !== lab.side) continue;
  for (const sd of ['right', 'left']) {
    if (lab[sd] === 'none' || !f.overlap?.[sd]) continue;
    const front = f.layer.parts.filter((p) => p.side === sd && p.part !== 'upper').every((p) => p.front);
    n++;
    if ((front ? 'front' : 'behind') === lab[sd]) ok++;
    else bad.push(`${lab.t}:${sd}`);
  }
}
// Flicker: order changes between consecutive frames with the same label.
let flips = 0;
for (let k = 1; k < track.length; k++) {
  const a = track[k - 1], b = track[k];
  if (!a.layer || !b.layer || b.i !== a.i + 1) continue;
  for (const p of b.layer.parts) {
    const q = a.layer.parts.find((x) => x.side === p.side && x.part === p.part);
    if (q && q.front !== p.front) flips++;
  }
}
const pct = n ? (100 * ok) / n : 0;
console.log(`criterion 3 (layers): ${n && pct >= 95 ? 'PASS' : 'FAIL'} ${ok}/${n} correct (${pct.toFixed(1)}%)${bad.length ? ' wrong: ' + bad.join(' ') : ''} · order changes over the run: ${flips}`);
process.exit(n && pct >= 95 ? 0 : 1);
