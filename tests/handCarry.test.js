import { describe, expect, it, vi } from 'vitest';
import { Group, Vector3, Box3, Mesh, BoxGeometry } from 'three';
import { BagRenderer } from '../src/tryon/bagRenderer.js';
import { bagPose, mirrorPose, pixelsPerMetre } from '../src/tryon/bagPose.js';
import { HandCarryTracker } from '../src/tryon/handCarry.js';
import { mannequinLandmarks, MANNEQUIN as frame } from '../src/tryon/mannequin.js';
import { buildRig } from '../src/tryon/rig.js';

const radians = (deg) => deg * Math.PI / 180;
const degrees = (rad) => rad * 180 / Math.PI;
const base = mannequinLandmarks();
const handleHeight = 0.092;
const ppm = pixelsPerMetre(buildRig(base, frame));
const point = (x, y, z = 0) => ({ x: x / frame.width, y: y / frame.height, z: z / frame.width, visibility: 1 });
const poseAt = (landmarks, opts) => bagPose(buildRig(landmarks, frame), landmarks, 'hand', frame, { handleHeight, ...opts });

function bentArm(angle) {
  const x = 210 + 110 * Math.sin(radians(angle));
  const y = 392 + 110 * Math.cos(radians(angle));
  const landmarks = mannequinLandmarks();
  landmarks[16] = point(x, y);
  landmarks[18] = point(x - 12, y + 48);
  landmarks[20] = point(x + 12, y + 48);
  return { landmarks, grip: { x, y: y + 0.07 * ppm } };
}

function handTurn(angle, { side = 'right', tilt = 0, visible = true } = {}) {
  const landmarks = mannequinLandmarks();
  const worldLandmarks = [];
  const [w, a, b] = side === 'right' ? [16, 18, 20] : [15, 19, 17];
  const wrist = landmarks[w];
  // The image landmarks show a fixed angle. Only the metric fingers turn.
  landmarks[a] = point(wrist.x * frame.width - 12, wrist.y * frame.height + 48);
  landmarks[b] = point(wrist.x * frame.width + 12, wrist.y * frame.height + 48);
  if (!visible) landmarks[b].visibility = 0.1;
  const rotate = (x, y, z) => ({
    x: x * Math.cos(radians(tilt)) - y * Math.sin(radians(tilt)),
    y: x * Math.sin(radians(tilt)) + y * Math.cos(radians(tilt)),
    z,
  });
  worldLandmarks[w] = rotate(0, 0, 0);
  for (const [index, sign] of [[a, -1], [b, 1]]) {
    worldLandmarks[index] = rotate(sign * 0.025 * Math.cos(radians(angle)), 0.1, sign * 0.025 * Math.sin(radians(angle)));
  }
  return { landmarks, worldLandmarks, side };
}

/** The knuckle line (right hand) tilted in the picture, clockwise on screen for deg > 0. */
function tiltImage(hands, deg) {
  const w = hands.landmarks[16];
  const c = { x: w.x * frame.width, y: w.y * frame.height + 48 };
  const d = { x: 12 * Math.cos(radians(deg)), y: 12 * Math.sin(radians(deg)) };
  hands.landmarks[18] = point(c.x - d.x, c.y - d.y);
  hands.landmarks[20] = point(c.x + d.x, c.y + d.y);
  return hands;
}

describe('hand carry', () => {
  it('keeps the handle within 3 cm of the grip through a 0–90° elbow bend', () => {
    const tracker = new HandCarryTracker();
    for (let i = 0; i <= 45; i++) {
      const { landmarks, grip } = bentArm(2 * i);
      const t = i / 30;
      const pose = tracker.update(poseAt(landmarks), 'right', t, t);
      const handle = { x: pose.bagTop.x, y: pose.bagTop.y - handleHeight * pose.ppm };
      expect(Math.hypot(handle.x - grip.x, handle.y - grip.y) / ppm).toBeLessThan(0.03);
      expect(pose.hold).toBe('hand');
    }
  });

  it('follows a moving hand closely (user: "túi theo tay chưa mượt")', () => {
    // Hand sweeping sideways at 0.5 m/s, poses at 15 fps (phone detection rate).
    const tracker = new HandCarryTracker();
    const k = 1000; // px per metre
    let out;
    for (let i = 0; i <= 9; i++) {
      const t = i / 15;
      const x = 200 + 0.5 * t * k;
      out = tracker.update({ pivot: { x, y: 300 }, ppm: k, ppmBody: k, handleHeight: 0.09, yaw: 0, roll: 0, handRotation: false }, 'right', t, t);
      if (i === 9) expect(Math.abs(x - out.pivot.x) / k).toBeLessThan(0.02); // < 2 cm behind (old pixel filter: 3.0 cm)
    }
    // ...and holds still at rest: 1 mm noise stays under 1 mm.
    const still = new HandCarryTracker();
    const xs = [];
    for (let i = 0; i < 30; i++) {
      const t = i / 15;
      xs.push(still.update({ pivot: { x: 200 + (i % 2 ? 1 : -1), y: 300 }, ppm: k, ppmBody: k, handleHeight: 0.09, yaw: 0, roll: 0 }, 'right', t, t).pivot.x);
    }
    const tail = xs.slice(10);
    expect(Math.max(...tail) - Math.min(...tail)).toBeLessThan(1);
  });

  it('slides to the hand found again after a miss instead of jumping (user: "giật giật như động đất")', () => {
    const k = 1000;
    const tracker = new HandCarryTracker();
    const at = (x, state, t) => tracker.update({ pivot: { x, y: 300 }, ppm: k, ppmBody: k, handleHeight: 0.09, yaw: 0, roll: 0, handState: state }, 'right', t, t).pivot.x;
    for (let i = 0; i < 10; i++) at(200, 'seen', i / 30);
    for (let i = 10; i < 15; i++) at(200, 'hold', i / 30); // missed: held where it was seen
    // Found 16 cm away: the user's clip jumped 165 px in one frame here.
    const xs = [];
    for (let i = 15; i < 30; i++) xs.push(at(360, 'seen', i / 30));
    const steps = xs.map((x, i) => x - (i ? xs[i - 1] : 200));
    expect(Math.max(...steps)).toBeLessThan(0.4 * 160);
    expect(Math.abs(xs[12] - 360)).toBeLessThan(2); // there within 0.4 s
  });

  it('keeps up with a moving hand (user clip 18:04: "bám tay chậm"), without running on when it stops or is missed', () => {
    const k = 1000;
    const hand = { qHand: [0, 0, 0, 1], qHang: [0, 0, 0, 1], confidence: 1 };
    const run = (lead, states) => {
      const tracker = new HandCarryTracker();
      tracker.tune = { ...tracker.tune, lead };
      const out = [];
      let x = 200;
      states.forEach((st, i) => {
        if (st === 'move') x += 1000 / 30; // 1 m/s
        const p = tracker.update({ pivot: { x, y: 300 }, ppm: k, ppmBody: k, handleHeight: 0.09, yaw: 0, roll: 0, hand, handState: st === 'hold' ? 'hold' : 'seen' }, 'right', i / 30, i / 30).pivot.x;
        out.push({ x, p });
      });
      return out;
    };
    const moveStop = [...Array(10).fill('still'), ...Array(20).fill('move'), ...Array(30).fill('still')];
    const lagOff = run(0, moveStop)[29];
    const lagOn = run(0.5, moveStop)[29];
    expect(lagOn.x - lagOn.p).toBeLessThan(0.75 * (lagOff.x - lagOff.p));
    // Stops: no more than 1 cm past the hand, and back on it.
    const on = run(0.5, moveStop);
    expect(Math.max(...on.slice(30).map((o) => o.p - o.x))).toBeLessThan(10);
    expect(Math.abs(on[59].p - on[59].x)).toBeLessThan(2);
    // Missed while moving: the bag is held, not pushed on by the hand's last speed.
    const missed = run(0.5, [...Array(10).fill('still'), ...Array(20).fill('move'), ...Array(15).fill('hold')]);
    const held = missed.slice(32).map((o) => o.p);
    expect(Math.max(...held) - Math.min(...held)).toBeLessThan(20);
    expect(Math.max(...held)).toBeLessThan(missed[29].x + 5);
  });

  it('keeps the same hold when the arm rocks across the old switching angle', () => {
    for (const angle of [35, 45, 39, 42, 38, 44, 35]) {
      expect(poseAt(bentArm(angle).landmarks).hold).toBe('hand');
    }
  });

  it('keeps shoulder straps hidden while holding and after wrist or elbow tracking loss', () => {
    const renderer = new BagRenderer();
    const straps = [{ visible: false }, { visible: false }];
    renderer.renderScale = 1;
    renderer.model = new Group();
    renderer.bag = {};
    renderer.anchors = [new Group(), new Group()];
    renderer.updateStrap = vi.fn();
    renderer.three = { THREE: { Vector3, Box3 }, renderer: { render: vi.fn() }, straps, size: { w: frame.width, h: frame.height, rs: 1 } };
    const render = (landmarks, t, carry = 'hand', sampleTime = t) =>
      renderer.render({ landmarks, rig: buildRig(landmarks, frame), carry, frame, t, sampleTime, strapLayer: false });

    render(base, 0, 'shoulder');
    expect(straps.every((strap) => strap.visible)).toBe(true);
    renderer.updateStrap.mockClear();
    const assertHand = () => {
      expect(renderer.lastPose).toMatchObject({ carry: 'hand', hold: 'hand', strap: null });
      expect(straps.some((strap) => strap.visible)).toBe(false);
      expect(renderer.strapLayer).toBeNull();
    };
    for (const [index, start] of [[16, 1], [14, 2]]) {
      render(base, start);
      assertHand();
      const grip = renderer.lastPose.pivot;
      const hidden = base.map((p, i) => i === index ? { ...p, visibility: 0.1 } : p);
      for (let i = 1; i < 12; i++) {
        render(hidden, start + i / 30);
        assertHand();
        expect(renderer.lastPose.pivot).toEqual(grip);
      }
      render(hidden, start + 0.41);
      expect(renderer.lastPose).toBeNull();
    }
    render(base, 3);
    render(base, 3.41, 'hand', 3); // the camera has sent no new pose
    expect(renderer.lastPose).toBeNull();
    expect(renderer.updateStrap).not.toHaveBeenCalled();
  });

  it.each(['right', 'left'])('follows the %s hand through a 90° yaw, with smooth loss and recovery', (side) => {
    const tracker = new HandCarryTracker();
    const at = (angle, t, visible = true) => {
      const hands = handTurn(angle, { side, visible });
      return tracker.update(poseAt(hands.landmarks, hands), side, t, t);
    };
    for (let i = 0; i <= 30; i++) {
      const pose = at(3 * i, i / 30);
      expect(Math.abs(degrees(pose.yaw) - 3 * i)).toBeLessThan(5);
    }
    const last = at(90, 1.2);
    for (let i = 1; i <= 3; i++) expect(at(90, 1.2 + i / 30, false).yaw).toBe(last.yaw);
    let previous = last.yaw;
    for (let i = 4; i <= 45; i++) {
      const pose = at(90, 1.2 + i / 30, false);
      expect(Math.abs(degrees(pose.yaw - previous))).toBeLessThanOrEqual(10.00001);
      previous = pose.yaw;
    }
    expect(degrees(previous)).toBeCloseTo(side === 'right' ? -45 : 45, 0);
    expect(Math.abs(degrees(at(90, 2.74).yaw - previous))).toBeLessThan(13);
  });

  it('clamps wrist tilt and yaw, and mirrors the pose without changing the chosen side', () => {
    const tilted = (deg) => {
      const hands = tiltImage(handTurn(0), deg);
      return poseAt(hands.landmarks, { ...hands, worldLandmarks: null });
    };
    // User: "xoay tay không thấy gì" (the old roll was 0.25x, at most 8°).
    expect(degrees(tilted(20).roll)).toBeCloseTo(-14, 0);
    expect(degrees(tilted(-20).roll)).toBeCloseTo(14, 0);
    expect(degrees(tilted(60).roll)).toBeCloseTo(-30, 5);
    const pose = tilted(20);
    expect(mirrorPose(pose, frame.width)).toMatchObject({ side: 'right', roll: -pose.roll, yaw: -pose.yaw, strap: null });
    const turned = handTurn(135);
    expect(degrees(poseAt(turned.landmarks, turned).yaw)).toBeCloseTo(110, 5);
  });

  it('renders the handle at the grip with zero pitch, including in the selfie view', () => {
    const renderer = new BagRenderer();
    renderer.renderScale = 1;
    renderer.handleHeight = handleHeight;
    renderer.model = new Group();
    renderer.three = { THREE: { Vector3, Box3 }, renderer: { render: vi.fn() }, straps: [], size: { w: frame.width, h: frame.height, rs: 1 } };
    const hands = tiltImage(handTurn(45, { tilt: 25 }), 25);
    const rig = buildRig(hands.landmarks, frame);
    for (const mirror of [false, true]) {
      renderer.render({ rig, frame, carry: 'hand', mirror, ...hands });
      const grip = renderer.lastPose.pivot;
      const handle = new Vector3(0, handleHeight, 0).applyMatrix4(renderer.model.matrixWorld);
      expect(handle.x).toBeCloseTo(mirror ? frame.width - grip.x : grip.x, 6);
      expect(-handle.y).toBeCloseTo(grip.y, 6);
      expect(renderer.model.rotation.x).toBe(0);
      expect(Math.abs(renderer.model.rotation.z)).toBeGreaterThan(0);
    }
  });

  it('gives the bag\'s screen box from its 3D box (the arm cut-out then reads nothing back from the GPU)', () => {
    const renderer = new BagRenderer();
    renderer.renderScale = 1;
    renderer.handleHeight = handleHeight;
    renderer.model = new Group();
    const body = new Mesh(new BoxGeometry(0.3, 0.2, 0.1));
    body.position.set(0, -0.2, 0); // hangs below the handle top (origin)
    renderer.model.add(body);
    renderer.three = { THREE: { Vector3, Box3 }, renderer: { render: vi.fn() }, straps: [], size: { w: frame.width, h: frame.height, rs: 1 } };
    const hands = handTurn(0);
    const rig = buildRig(hands.landmarks, frame);
    for (const mirror of [false, true]) {
      renderer.render({ rig, frame, carry: 'hand', mirror, ...hands });
      const b = renderer.screenBox;
      const ppm = renderer.model.scale.x;
      // Every corner of the body, projected (x, -y), lies in the box; the box is no wider than the body turned.
      const corners = new Box3().setFromObject(body);
      expect(b.x).toBeCloseTo(corners.min.x, 6);
      expect(b.y).toBeCloseTo(-corners.max.y, 6);
      expect(b.w).toBeLessThanOrEqual(0.3 * ppm * 1.5 + 1e-6);
      expect(b.y).toBeGreaterThan(-renderer.model.position.y - 1e-6); // below the handle top
    }
    renderer.render({ rig, frame, carry: 'shoulder', ...hands });
    expect(renderer.screenBox).toBeNull(); // straps: read from the rendered layer instead
  });
});
