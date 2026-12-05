import { describe, it, expect } from 'vitest';
import { LayerOrder } from '../src/tryon/layerOrder.js';

// Body frame stub (shape of buildBodyFrame): world joints in metres, depth = z
// (larger = farther from the camera). Facing the camera, arms hanging.
function bodyWith(changes = {}, yaw = 0) {
  const J = {
    11: [0.17, -0.48, 0], 12: [-0.17, -0.48, 0],
    13: [0.2, -0.2, 0], 14: [-0.2, -0.2, 0],
    15: [0.21, 0.05, 0], 16: [-0.21, 0.05, 0],
    23: [0.1, 0, 0], 24: [-0.1, 0, 0],
    ...changes,
  };
  return { yaw, up: [0, -1, 0], across: [1, 0, 0], fwd: [0, 0, -1], depth: (p) => p[2], world: (i) => J[i] || null };
}
const pose = (bagDepth, side = 'right') => ({ side, bagDepth, carry: 'shoulder' });
const front = (r, side, part) => r.parts.find((p) => p.side === side && p.part === part).front;

describe('LayerOrder', () => {
  it('hanging arm is in front even with the measured depth bias', () => {
    for (const z of [0.15, -0.15]) {
      const r = new LayerOrder().update(bodyWith({ 14: [-0.2, -0.2, z], 16: [-0.21, 0.05, z] }), pose(0));
      expect(front(r, 'right', 'fore')).toBe(true);
      expect(front(r, 'right', 'hand')).toBe(true);
    }
  });

  it('crossed arms are in front', () => {
    const r = new LayerOrder().update(bodyWith({ 15: [-0.1, -0.15, -0.3], 16: [0.1, -0.15, -0.3], 13: [0.2, -0.2, -0.1], 14: [-0.2, -0.2, -0.1] }), pose(0.02));
    expect(r.parts.every((p) => p.front)).toBe(true);
  });

  it('hand behind the back is behind the bag', () => {
    const r = new LayerOrder().update(bodyWith({ 14: [-0.2, -0.2, 0.1], 16: [-0.15, 0.05, 0.35] }), pose(0));
    expect(front(r, 'right', 'hand')).toBe(false);
    expect(front(r, 'right', 'upper')).toBe(true);
  });

  it('does not flicker when the depth wobbles around the threshold', () => {
    const lo = new LayerOrder();
    let changes = 0;
    let last = null;
    for (let i = 0; i < 20; i++) {
      const z = i % 2 ? 0.27 : 0.31;
      const r = lo.update(bodyWith({ 14: [-0.2, -0.2, z], 16: [-0.21, 0.05, z] }), pose(0));
      const f = front(r, 'right', 'fore');
      if (last != null && f !== last) changes++;
      last = f;
    }
    expect(changes).toBeLessThanOrEqual(1);
  });

  it('back to the camera: the arm nearer the camera is in front', () => {
    const r = new LayerOrder().update(bodyWith({ 15: [0.21, 0.05, -0.1], 13: [0.2, -0.2, -0.05] }, Math.PI), pose(0.05));
    expect(front(r, 'left', 'hand')).toBe(true);
  });

  it('side-on with the bag on the near side: the far arm is behind the bag', () => {
    const r = new LayerOrder().update(bodyWith({ 13: [0, -0.2, 0.25], 15: [0, 0.05, 0.25] }, -Math.PI / 2), pose(-0.15));
    expect(front(r, 'left', 'fore')).toBe(false);
    expect(front(r, 'left', 'hand')).toBe(false);
  });

  it('bag behind the body when it is turned away', () => {
    // Person's left side toward the camera: the right hip (and the bag beside it) are farther away.
    const b = bodyWith({ 23: [0, 0, -0.1], 24: [0, 0, 0.1] }, Math.PI / 2);
    expect(new LayerOrder().update(b, pose(0.18)).bagBehindBody).toBe(true);
    expect(new LayerOrder().update(bodyWith(), pose(0.02)).bagBehindBody).toBe(false);
  });

  it('three-quarter turn (~30°): the bag is not behind the body', () => {
    // Regression (final review): compared with the hips' middle + 8 cm, a
    // shoulder bag went "behind" at ~27° and the whole person covered it.
    // Turned 30° away: right hip 5 cm farther, the bag 4 cm past that hip.
    const b = bodyWith({ 23: [0.09, 0, -0.05], 24: [-0.09, 0, 0.05] });
    expect(new LayerOrder().update(b, pose(0.09)).bagBehindBody).toBe(false);
  });

  it('bag behind the body: hysteresis against the near hip (on above 6 cm, off under 3 cm)', () => {
    const b = bodyWith({ 23: [0.05, 0, -0.08], 24: [-0.05, 0, 0.08] });
    const lo = new LayerOrder();
    expect(lo.update(b, pose(0.08 + 0.05)).bagBehindBody).toBe(false);
    expect(lo.update(b, pose(0.08 + 0.07)).bagBehindBody).toBe(true);
    for (const d of [0.045, 0.065, 0.04, 0.05]) expect(lo.update(b, pose(0.08 + d)).bagBehindBody).toBe(true);
    expect(lo.update(b, pose(0.08 + 0.02)).bagBehindBody).toBe(false);
    // side left compares with the left hip (23)
    expect(new LayerOrder().update(b, pose(-0.08 + 0.07, 'left')).bagBehindBody).toBe(true);
    expect(new LayerOrder().update(b, pose(0.08 + 0.07, 'left')).bagBehindBody).toBe(true);
    expect(new LayerOrder().update(b, pose(-0.08 + 0.02, 'left')).bagBehindBody).toBe(false);
  });

  it('hand carry: a wrist depth reading behind the hip never hides the bag (only the turn does)', () => {
    // iPhone clip 2026-12-03: hand held in front of the belly, wrist read 6+ cm
    // behind the hip -> person pasted over the bag, only its outline showed.
    const lo = new LayerOrder();
    for (const d of [0.07, 0.15, 0.3]) expect(lo.update(bodyWith(), { side: 'right', bagDepth: d, carry: 'hand' }).bagBehindBody).toBe(false);
    expect(new LayerOrder().update(bodyWith({}, Math.PI / 3), { side: 'right', bagDepth: 0, carry: 'hand' }).bagBehindBody).toBe(true);
  });

  it('bag side turned away 45° or more: behind the body even when the depth reads close', () => {
    // User's iPhone clip (2026-12-01 20:36): at yaw 53° (bag side turned away)
    // the bag was still drawn over the body as an edge-on sliver; the bag-vs-hip
    // depth (a few cm, noisy) had not crossed 6 cm. The turn angle is steadier.
    const near = (yaw) => bodyWith({}, yaw); // hips level in depth: the depth rule alone says "front"
    expect(new LayerOrder().update(near((53 * Math.PI) / 180), pose(0.02)).bagBehindBody).toBe(true);
    expect(new LayerOrder().update(near((-53 * Math.PI) / 180), pose(0.02, 'left')).bagBehindBody).toBe(true);
    // turned the other way (bag side toward the camera): in front
    expect(new LayerOrder().update(near((-53 * Math.PI) / 180), pose(0.02)).bagBehindBody).toBe(false);
    // three-quarter turn away (30°): in front
    expect(new LayerOrder().update(near((30 * Math.PI) / 180), pose(0.02)).bagBehindBody).toBe(false);
    // hysteresis: on at 45°, off under 35°
    const lo = new LayerOrder();
    const at = (deg) => lo.update(near((deg * Math.PI) / 180), pose(0.02)).bagBehindBody;
    expect(at(40)).toBe(false);
    expect(at(46)).toBe(true);
    expect(at(38)).toBe(true);
    expect(at(33)).toBe(false);
  });

  it('without a body frame every arm part is in front', () => {
    const r = new LayerOrder().update(null, pose(null));
    expect(r.parts.length).toBe(6);
    expect(r.parts.every((p) => p.front)).toBe(true);
    expect(r.bagBehindBody).toBe(false);
  });
});
