import { describe, it, expect } from 'vitest';
import { BagHandTracker, palmPx, cropHasExpected, handResult, wholeFrameNeeded, HAND_LABEL, PALM_M, TRACK } from '../src/tryon/bagHand.js';

const size = { width: 1280, height: 720 };

/**
 * 21 landmarks of a fist at grip (cx, cy) with palm scale L (px), normalised to
 * `size`; z in the same units as x. turn: rotation about the vertical (rad).
 */
function fist(cx, cy, L, turn = 0) {
  const pts = {
    0: [0, -0.9, 0], 1: [-0.3, -0.7, 0], 2: [-0.4, -0.5, 0], 3: [-0.45, -0.3, 0], 4: [-0.45, -0.15, 0],
    5: [-0.35, -0.1, 0], 9: [-0.1, -0.1, 0], 13: [0.12, -0.1, 0], 17: [0.33, -0.1, 0],
    6: [-0.35, 0.1, 0], 10: [-0.1, 0.1, 0], 14: [0.12, 0.1, 0], 18: [0.33, 0.1, 0],
    7: [-0.35, 0.2, 0], 11: [-0.1, 0.2, 0], 15: [0.12, 0.2, 0], 19: [0.33, 0.2, 0],
    8: [-0.35, 0.25, 0], 12: [-0.1, 0.25, 0], 16: [0.12, 0.25, 0], 20: [0.33, 0.25, 0],
  };
  return Array.from({ length: 21 }, (_, i) => {
    const [x, y, z] = pts[i];
    const xr = x * Math.cos(turn) + z * Math.sin(turn);
    const zr = -x * Math.sin(turn) + z * Math.cos(turn);
    return { x: (cx + xr * L) / size.width, y: (cy + y * L) / size.height, z: (zr * L) / size.width };
  });
}
const result = (...hands) => ({
  landmarks: hands.map((h) => h.lm),
  worldLandmarks: hands.map(() => []),
  handedness: hands.map((h) => ({ label: h.label, score: h.score })),
});
const RIGHT = HAND_LABEL.right; // the person's right hand as MediaPipe labels it (unmirrored frame)
const LEFT = HAND_LABEL.left;
const grip = (out) => {
  const g = [5, 6, 9, 10, 13, 14, 17, 18].reduce((a, i) => ({ x: a.x + out.image[i].x / 8, y: a.y + out.image[i].y / 8 }), { x: 0, y: 0 });
  return g;
};
const step = (tr, tMs, full, hint = null) => tr.update({ full, size }, hint, tMs);
const POSE0 = { hand: { x: 500, y: 450 }, ok: true, ppm: 500, fresh: true, frontal: true };

describe('BagHandTracker: which hand carries the bag', () => {
  const pose = (x, y, other = null, extra = {}) => ({ hand: { x, y }, ok: true, other, otherOk: !!other, ppm: 500, fresh: true, ...extra });

  it('two hands labelled its side: the one at the pose model\'s hand (body front-on)', () => {
    const tr = new BagHandTracker({ side: 'right' });
    const out = step(tr, 0, result({ lm: fist(400, 450, 60), label: RIGHT, score: 0.8 }, { lm: fist(800, 450, 60), label: RIGHT, score: 0.75 }), pose(790, 440, null, { frontal: true }));
    expect(grip(out).x).toBeCloseTo(800, 0);
  });

  it('turned: not found because the pose model says so (it swaps sides), only by its label', () => {
    const tr = new BagHandTracker({ side: 'right' });
    expect(step(tr, 0, result({ lm: fist(800, 450, 60), label: LEFT, score: 0.6 }), pose(790, 440))).toBeNull();
    expect(grip(step(tr, 33, result({ lm: fist(400, 450, 60), label: RIGHT, score: 0.9 }), pose(790, 440))).x).toBeCloseTo(400, 0);
  });

  it('front-on the label is trusted too: not a hand it calls the other one, even at the pose model\'s hand', () => {
    const tr = new BagHandTracker({ side: 'right' });
    expect(step(tr, 0, result({ lm: fist(800, 450, 60), label: LEFT, score: 0.95 }), pose(790, 440, null, { frontal: true }))).toBeNull();
  });

  it('no body: found by its label alone, side-on too (user clip 16-28 s); not a hand labelled the other side', () => {
    const tr = new BagHandTracker({ side: 'right' });
    expect(step(tr, 0, result({ lm: fist(800, 450, 60), label: LEFT, score: 0.99 }), null)).toBeNull(); // the near hand, side-on
    expect(step(tr, 33, result({ lm: fist(800, 450, 60), label: RIGHT, score: 0.6 }), null)).toBeNull(); // not sure enough
    expect(grip(step(tr, 66, result({ lm: fist(520, 500, 40), label: RIGHT, score: 0.95 }), null)).x).toBeCloseTo(520, 0);
  });

  it('keeps following its hand without the body (user clip 28-41 s: arm toward the camera, body lost)', () => {
    const tr = new BagHandTracker({ side: 'right' });
    step(tr, 0, result({ lm: fist(800, 450, 60), label: RIGHT, score: 0.9 }), pose(800, 450, null, { frontal: true }));
    for (let k = 1; k <= 60; k++) {
      // the hand comes toward the camera (bigger); its label wavers
      const out = step(tr, k * 33, result({ lm: fist(800 - k, 450, 60 * (1 + k / 120)), label: RIGHT, score: k % 3 ? 0.99 : 0.55 }), null);
      expect(out?.state).toBe('seen');
    }
  });

  it('a hand far from where the bag hand should be is not it', () => {
    const tr = new BagHandTracker({ side: 'right' });
    step(tr, 0, result({ lm: fist(800, 450, 60), label: RIGHT, score: 0.96 }), pose(800, 450, null, { frontal: true }));
    const out = step(tr, 33, result({ lm: fist(400, 450, 60), label: RIGHT, score: 0.96 }));
    expect(out.state).toBe('coast');
    expect(grip(out).x).toBeCloseTo(800, 0);
  });

  it('missed while the hand swung far: a hand surely labelled its side is taken anywhere (user clip 18:04: 45 such finds turned away)', () => {
    const tr = new BagHandTracker({ side: 'right' });
    step(tr, 0, result({ lm: fist(800, 450, 60), label: RIGHT, score: 0.96 }), pose(800, 450, null, { frontal: true }));
    for (let k = 1; k <= 3; k++) expect(step(tr, k * 33, result()).state).toBe('coast');
    // 500 px away (> gateMax palms): was held at 800 until let go. Seen there twice: taken.
    expect(step(tr, 4 * 33, result({ lm: fist(300, 450, 60), label: RIGHT, score: 0.96 })).state).toBe('coast');
    const out = step(tr, 5 * 33, result({ lm: fist(295, 450, 60), label: RIGHT, score: 0.96 }));
    expect(out.state).toBe('seen');
    expect(grip(out).x).toBeCloseTo(295, 0);
    // ...and followed from there (a fresh track, not the old motion).
    expect(grip(step(tr, 6 * 33, result({ lm: fist(290, 450, 60), label: RIGHT, score: 0.96 }))).x).toBeCloseTo(290, 0);
  });

  it('missed: taken at once where the pose model\'s hand for its side is (body front-on)', () => {
    const tr = new BagHandTracker({ side: 'right' });
    step(tr, 0, result({ lm: fist(800, 450, 60), label: RIGHT, score: 0.96 }), pose(800, 450, null, { frontal: true }));
    for (let k = 1; k <= 3; k++) step(tr, k * 33, result());
    const out = step(tr, 4 * 33, result({ lm: fist(300, 450, 60), label: RIGHT, score: 0.96 }), pose(305, 445, null, { frontal: true }));
    expect(out.state).toBe('seen');
  });

  it('missed: one whole-frame read calling the left hand \'Right\' does not take the bag there (user clip 08:45, 46.9 s)', () => {
    const tr = new BagHandTracker({ side: 'right' });
    step(tr, 0, result({ lm: fist(400, 450, 60), label: RIGHT, score: 0.96 }), pose(400, 450, null, { frontal: true }));
    for (let k = 1; k <= 3; k++) step(tr, k * 33, result());
    expect(step(tr, 4 * 33, result({ lm: fist(800, 450, 60), label: RIGHT, score: 0.95 })).state).toBe('coast');
    expect(step(tr, 5 * 33, result({ lm: fist(805, 450, 60), label: LEFT, score: 0.99 })).state).toBe('coast');
  });

  it('missed: not taken far away when its label is unsure, nor in the first 100 ms', () => {
    const tr = new BagHandTracker({ side: 'right' });
    step(tr, 0, result({ lm: fist(800, 450, 60), label: RIGHT, score: 0.96 }), pose(800, 450, null, { frontal: true }));
    expect(step(tr, 33, result({ lm: fist(300, 450, 60), label: RIGHT, score: 0.96 })).state).toBe('coast');
    for (let k = 2; k <= 6; k++) expect(step(tr, k * 33, result({ lm: fist(300, 450, 60), label: RIGHT, score: 0.8 })).state).toBe('coast');
  });

  it('two hands in reach (hands crossing): keeps the one whose label it has been seeing', () => {
    const tr = new BagHandTracker({ side: 'right' });
    for (let k = 0; k < 10; k++) step(tr, k * 33, result({ lm: fist(700, 450, 60), label: RIGHT, score: 0.95 }), pose(700, 450, null, { frontal: true }));
    const out = step(tr, 10 * 33, result({ lm: fist(690, 450, 60), label: LEFT, score: 0.95 }, { lm: fist(730, 450, 60), label: RIGHT, score: 0.95 }));
    expect(grip(out).x).toBeCloseTo(730, 0);
  });

  it('hands crossing in a turn (user clip 23.3 s): the left hand comes out where the right one was; not taken, the right one is', () => {
    const tr = new BagHandTracker({ side: 'right' });
    for (let k = 0; k < 10; k++) step(tr, k * 33, result({ lm: fist(700, 430, 55), label: RIGHT, score: 0.95 }), k ? null : POSE0);
    let out = step(tr, 10 * 33, result({ lm: fist(702, 422, 52), label: LEFT, score: 0.95 }));
    expect(out.state).toBe('coast'); // one frame: may be this hand labelled wrong
    for (let k = 11; k < 14; k++) out = step(tr, k * 33, result({ lm: fist(702, 422, 52), label: LEFT, score: 0.95 }, { lm: fist(534, 544, 50), label: RIGHT, score: 0.9 }));
    expect(grip(out).x).toBeCloseTo(534, 0);
  });

  it('coasting with a wide gate: not a hand labelled the other side at 0.77 (user clip 59.0 s)', () => {
    const tr = new BagHandTracker({ side: 'right' });
    for (let k = 0; k < 10; k++) step(tr, k * 33, result({ lm: fist(400 + 20 * k, 350, 52), label: RIGHT, score: 0.95 }), k ? null : POSE0);
    for (let k = 10; k < 16; k++) step(tr, k * 33, result());
    const out = step(tr, 16 * 33, result({ lm: fist(800, 430, 52), label: LEFT, score: 0.77 }));
    expect(out?.state ?? null).not.toBe('seen');
  });

  it('the crop and the whole frame disagree on one hand\'s label: both count (user clip 16.3 s)', () => {
    const tr = new BagHandTracker({ side: 'right' });
    const crop = result({ lm: fist(128, 128, 40).map((p) => ({ x: (p.x * size.width) / 256, y: (p.y * size.height) / 256, z: (p.z * size.width) / 256 })), label: RIGHT, score: 0.8 });
    const box = { x0: 572, y0: 272, s: 256 };
    expect(new BagHandTracker({ side: 'right' }).update({ crop, box, size }, null, 0)).not.toBeNull(); // the crop alone: taken
    const full = result({ lm: fist(700, 400, 40), label: LEFT, score: 1 });
    expect(tr.update({ crop, box, full, size }, null, 0)).toBeNull(); // with the whole frame's read: 0.4
  });

  it('labelled the other side more than not for a while: let go', () => {
    const tr = new BagHandTracker({ side: 'right' });
    step(tr, 0, result({ lm: fist(700, 450, 60), label: RIGHT, score: 0.9 }), null);
    let out;
    for (let k = 1; k <= 12 && out !== null; k++) out = step(tr, k * 33, result({ lm: fist(700, 450, 60), label: LEFT, score: 0.55 }));
    expect(out).toBeNull();
    expect(tr.debug().state).toBe('wrong hand');
  });

  it('follows a fast hand by its predicted position, not only its last one', () => {
    const tr = new BagHandTracker({ side: 'right' });
    // 30 px per frame (~1.7 m/s at 500 px/m) to the right
    for (let k = 0; k <= 10; k++) {
      const out = step(tr, k * 33, result({ lm: fist(500 + 30 * k, 450, 60), label: RIGHT, score: 0.9 }), k ? null : pose(500, 450, null, { frontal: true }));
      expect(out.state).toBe('seen');
    }
    const { crop } = tr.plan(size, null, 11 * 33);
    expect(crop.x0 + crop.s / 2).toBeGreaterThan(500 + 30 * 10 + 15); // ahead of the last sighting
  });
});

describe('BagHandTracker: misses ("nội suy")', () => {
  // User clip 2026-12-03 14:51: running on along the last motion overshot by
  // up to 120 px, and the bag jumped back when the hand was found; and
  // "sao lại biến mất rồi hiện lại": it was hidden 0.4 s after a miss.
  it('a miss with no body: the bag stays where the hand was seen (no drift) for holdMs, then lets go', () => {
    const tr = new BagHandTracker({ side: 'right' });
    for (let k = 0; k <= 10; k++) step(tr, k * 33, result({ lm: fist(500 + 20 * k, 450, 60), label: RIGHT, score: 0.9 }), k ? null : POSE0);
    const states = new Set();
    for (let t = 11 * 33; t <= 10 * 33 + TRACK.holdMs; t += 33) {
      const out = step(tr, t, result());
      expect(grip(out).x).toBeCloseTo(700, 0);
      states.add(out.state);
    }
    expect([...states]).toEqual(['coast', 'hold']);
    expect(step(tr, 10 * 33 + TRACK.holdMs + 50, result())).toBeNull();
  });

  it('a frame the hand model skipped (slow device): the bag moves on with the hand', () => {
    const tr = new BagHandTracker({ side: 'right' });
    for (let k = 0; k <= 10; k++) step(tr, k * 33, result({ lm: fist(500 + 20 * k, 450, 60), label: RIGHT, score: 0.9 }), k ? null : POSE0);
    const out = tr.update({ skipped: true, size }, null, 11 * 33);
    expect(out.state).toBe('predicted');
    expect(grip(out).x).toBeGreaterThan(710);
    expect(grip(out).x).toBeLessThan(725);
  });

  it('a miss with the body in view: the bag follows the pose model\'s hand plus the fist\'s offset from it', () => {
    const tr = new BagHandTracker({ side: 'right' });
    // Seen: the pose hand point 30 px left of and 20 px above the fist.
    for (let k = 0; k <= 10; k++) step(tr, k * 33, result({ lm: fist(500, 450, 60), label: RIGHT, score: 0.9 }), { ...POSE0, hand: { x: 470, y: 430 } });
    // Missed while the arm moves 15 px a frame: the pose hand moves, the bag with it.
    let out;
    for (let k = 1; k <= 60; k++) {
      out = step(tr, (10 + k) * 33, result(), { ...POSE0, hand: { x: 470 + 15 * k, y: 430 } });
      expect(out.state).toBe('pose');
      expect(grip(out).x).toBeCloseTo(500 + 15 * k, 0);
      expect(grip(out).y).toBeCloseTo(450, 0);
    }
    // 2 s missed, still shown; the crop follows it too.
    const { crop } = tr.plan(size, null, 71 * 33);
    expect(crop.x0 + crop.s / 2).toBeCloseTo(1400 - 0, -2);
    // A pose hand point far from the bag (the pose swapped sides, or a bad read): not followed.
    out = step(tr, 71 * 33, result(), { ...POSE0, hand: { x: 300, y: 300 } });
    expect(out.state).not.toBe('pose');
    expect(grip(out).x).toBeCloseTo(1400, 0);
  });

  it('side-on, the right hand hidden: not following the pose hands onto the left hand (user clip 08:45, 16-23 s)', () => {
    const tr = new BagHandTracker({ side: 'right' });
    for (let k = 0; k <= 10; k++) step(tr, k * 33, result({ lm: fist(480, 450, 60), label: RIGHT, score: 0.9 }), { ...POSE0, hand: { x: 475, y: 445 } });
    // Both pose hands slide onto the near (left) hand, which the hand model labels Left.
    const near = (k) => step(tr, k * 33, result({ lm: fist(540, 450, 60), label: LEFT, score: 0.99 }), { ...POSE0, hand: { x: 535, y: 445 }, other: { x: 545, y: 450 }, otherOk: true });
    let out = near(11);
    expect(out.state).not.toBe('pose');
    expect(grip(out).x).toBeCloseTo(480, 0); // held where the right hand was
    for (let k = 12; (k - 11) * 33 < TRACK.otherHandMs; k++) {
      out = near(k);
      expect(out).not.toBeNull(); // held a while: often this very hand, labelled wrong for a moment
    }
    out = near(11 + Math.ceil(TRACK.otherHandMs / 33));
    expect(out).toBeNull(); // the left hand stayed there: hidden
  });

  it('both hands close, the carrying one missed for a quarter second: the bag stays, it does not blink out (live 2026-12-04: "mất 1 lúc rồi hiện lại")', () => {
    const tr = new BagHandTracker({ side: 'right' });
    for (let k = 0; k <= 10; k++) step(tr, k * 33, result({ lm: fist(480, 450, 60), label: RIGHT, score: 0.9 }));
    // the other hand right beside it, the carrying one missed for 8 frames (blur), then seen again
    for (let k = 11; k <= 18; k++) expect(step(tr, k * 33, result({ lm: fist(540, 450, 60), label: LEFT, score: 0.99 }))).not.toBeNull();
    expect(step(tr, 19 * 33, result({ lm: fist(485, 450, 60), label: RIGHT, score: 0.9 })).state).toBe('seen');
  });

  it('a miss while the arm swings on: the pose hand already 0.35 m on after 0.15 s is followed (it stood still)', () => {
    const tr = new BagHandTracker({ side: 'right' });
    // palm 60 px for 0.08 m: 750 px/m
    for (let k = 0; k <= 10; k++) step(tr, k * 33, result({ lm: fist(500 + 20 * k, 450, 60), label: RIGHT, score: 0.9 }), { ...POSE0, hand: { x: 470 + 20 * k, y: 430 } });
    let out;
    for (let k = 1; k <= 5; k++) out = step(tr, (10 + k) * 33, result(), k < 5 ? null : { ...POSE0, hand: { x: 670 + 0.35 * 750, y: 430 } });
    expect(out.state).toBe('pose');
    expect(grip(out).x).toBeCloseTo(700 + 0.35 * 750, 0);
  });

  it('follows whichever pose hand is at the bag (the pose model swaps its sides)', () => {
    const tr = new BagHandTracker({ side: 'right' });
    for (let k = 0; k <= 10; k++) step(tr, k * 33, result({ lm: fist(500, 450, 60), label: RIGHT, score: 0.9 }), { ...POSE0, hand: { x: 500, y: 440 }, other: { x: 900, y: 440 }, otherOk: true });
    const out = step(tr, 11 * 33, result(), { ...POSE0, hand: { x: 900, y: 440 }, other: { x: 510, y: 440 }, otherOk: true });
    expect(out.state).toBe('pose');
    expect(grip(out).x).toBeCloseTo(510, 0);
  });

  it('takes the hand back where the prediction says, after a miss', () => {
    const tr = new BagHandTracker({ side: 'right' });
    for (let k = 0; k <= 10; k++) step(tr, k * 33, result({ lm: fist(500 + 20 * k, 450, 60), label: RIGHT, score: 0.9 }), k ? null : POSE0);
    for (let k = 11; k <= 14; k++) step(tr, k * 33, result());
    const out = step(tr, 15 * 33, result({ lm: fist(800, 450, 60), label: RIGHT, score: 0.6 }));
    expect(out.state).toBe('seen');
  });

  it('found again: not a "hand" far smaller than this hand lately, nor one off the body\'s scale', () => {
    const tr = new BagHandTracker({ side: 'right' });
    for (let k = 0; k <= 10; k++) step(tr, k * 33, result({ lm: fist(500, 450, 50), label: RIGHT, score: 0.9 }), k ? null : POSE0);
    for (let k = 11; k <= 40; k++) step(tr, k * 33, result());
    expect(step(tr, 41 * 33, result({ lm: fist(900, 450, 15), label: RIGHT, score: 0.95 }))).toBeNull(); // a third of the size
    expect(step(tr, 42 * 33, result({ lm: fist(900, 450, 110), label: RIGHT, score: 0.95 })).state).toBe('seen'); // bigger: came toward the camera
    const fresh = new BagHandTracker({ side: 'right' });
    expect(step(fresh, 0, result({ lm: fist(500, 450, 12), label: RIGHT, score: 0.95 }), POSE0)).toBeNull(); // palm ~1.6 cm at this body scale
  });

  it('lost for longer (behind the body): of two hands labelled its side, the one where it went', () => {
    const tr = new BagHandTracker({ side: 'right' });
    for (let k = 0; k <= 10; k++) step(tr, k * 33, result({ lm: fist(500, 450, 60), label: RIGHT, score: 0.9 }), k ? null : POSE0);
    for (let k = 11; k <= 50; k++) step(tr, k * 33, result());
    expect(tr.track).toBeNull();
    const out = step(tr, 41 * 33, result({ lm: fist(1000, 450, 60), label: RIGHT, score: 0.99 }, { lm: fist(540, 470, 60), label: RIGHT, score: 0.8 }));
    expect(grip(out).x).toBeCloseTo(540, 0);
  });
});

describe('BagHandTracker: where to look', () => {
  it('crop on the predicted hand, sized from the hand (side-on the body scale collapses)', () => {
    const tr = new BagHandTracker({ side: 'right' });
    step(tr, 0, result({ lm: fist(700, 400, 60), label: RIGHT, score: 0.9 }), { hand: { x: 700, y: 400 }, ok: true, ppm: 500, fresh: true, frontal: true });
    const len = palmPx(tr.track.image);
    const { crop, full } = tr.plan(size, { hand: { x: 300, y: 300 }, ppm: 100, fresh: true }, 33);
    expect(full).toBe(false); // the whole frame was searched 33 ms ago: not again yet
    expect(crop.x0 + crop.s / 2).toBeCloseTo(700, 0);
    expect(crop.s).toBeCloseTo(Math.max(6 * len, 0.2 * 720), 0);
  });

  it('a hand first seen in part (small): the crop is still big enough for the whole hand at the body\'s scale', () => {
    const tr = new BagHandTracker({ side: 'right' });
    step(tr, 0, result({ lm: fist(500, 500, 17), label: RIGHT, score: 0.9 }), { ...POSE0, hand: { x: 500, y: 500 }, ppm: 650, frontal: false }); // side-on
    expect(tr.track).not.toBeNull();
    expect(tr.track.len * TRACK.cropPalms).toBeLessThan(0.4 * 650);
    const { crop } = tr.plan(size, { hand: { x: 500, y: 500 }, ppm: 650, fresh: true }, 33);
    expect(crop.s).toBeGreaterThanOrEqual(0.4 * 650 - 1e-6);
    // ...and the whole hand, seen next, is taken up (bigger, not another hand)
    let out;
    for (let k = 1; k <= 8; k++) out = step(tr, k * 33, result({ lm: fist(505, 500, Math.min(50, 17 * 1.6 ** k)), label: RIGHT, score: 0.9 }));
    expect(out.state).toBe('seen');
    expect(out.len).toBeGreaterThan(30);
  });

  it('nothing tracked: around the pose model\'s hand; no pose either: the whole frame', () => {
    const tr = new BagHandTracker({ side: 'right' });
    const a = tr.plan(size, { hand: { x: 300, y: 500 }, ppm: 500, fresh: true }, 0);
    expect(a.crop.x0 + a.crop.s / 2).toBeCloseTo(300, 0);
    expect(a.crop.s).toBeCloseTo(0.64 * 500, 0);
    const b = tr.plan(size, null, 33);
    expect(b.crop).toBeNull();
    expect(b.full).toBe('always');
    expect(tr.fullDue(33)).toBe(true);
  });

  it('the whole frame: always when there is nothing to crop around; else only when the crop misses the hand', () => {
    const lm = fist(128, 128, 30).map((p) => ({ x: (p.x * size.width) / 256, y: (p.y * size.height) / 256, z: p.z }));
    const expect0 = { x: 0.5, y: 0.5, r: 0.1 };
    expect(wholeFrameNeeded({ crop: null, full: 'always' }, null)).toBe(true);
    expect(wholeFrameNeeded({ full: 'ifMissed', expect: expect0 }, { landmarks: [lm] })).toBe(false);
    expect(wholeFrameNeeded({ full: 'ifMissed', expect: expect0 }, { landmarks: [] })).toBe(true);
    expect(wholeFrameNeeded({ full: false, expect: expect0 }, { landmarks: [] })).toBe(false);
  });

  it('the whole frame is searched every 200 ms while the hand is seen, every 66 ms once it is missed', () => {
    const tr = new BagHandTracker({ side: 'right' });
    step(tr, 0, result({ lm: fist(800, 450, 60), label: RIGHT, score: 0.96 }), POSE0);
    step(tr, 33, result({ lm: fist(805, 450, 60), label: RIGHT, score: 0.96 }));
    expect(tr.fullDue(80)).toBe(false); // seen 47 ms ago, searched 47 ms ago
    expect(tr.fullDue(90)).toBe(false); // missed 57 ms: still the 200 ms pace
    const t2 = new BagHandTracker({ side: 'right' });
    step(t2, 0, result({ lm: fist(800, 450, 60), label: RIGHT, score: 0.96 }), POSE0);
    step(t2, 33, result());
    expect(t2.fullDue(66)).toBe(false); // missed 66 ms but searched at 33
    expect(t2.fullDue(100)).toBe(true);
  });

  it('handResult: plain landmarks with each hand\'s label (MediaPipe result shape)', () => {
    const r = handResult({ landmarks: [[{ x: 0.1, y: 0.2, z: 0.3, visibility: 0 }]], worldLandmarks: [[{ x: 1, y: 2, z: 3 }]], handedness: [[{ categoryName: 'Right', score: 0.93, index: 0 }]] });
    expect(r).toEqual({ landmarks: [[{ x: 0.1, y: 0.2, z: 0.3 }]], worldLandmarks: [[{ x: 1, y: 2, z: 3 }]], handedness: [{ label: 'Right', score: 0.93 }] });
  });

  it('cropHasExpected: not a hand surely labelled the other side (the whole frame is searched then)', () => {
    const lm = fist(128, 128, 30).map((p) => ({ x: (p.x * size.width) / 256, y: (p.y * size.height) / 256, z: p.z }));
    const at = { landmarks: [lm], handedness: [{ label: LEFT, score: 0.98 }] };
    expect(cropHasExpected(at, { x: 0.5, y: 0.5, r: 0.1, label: RIGHT })).toBe(false);
    expect(cropHasExpected({ ...at, handedness: [{ label: RIGHT, score: 0.9 }] }, { x: 0.5, y: 0.5, r: 0.1, label: RIGHT })).toBe(true);
    expect(cropHasExpected({ ...at, handedness: [{ label: LEFT, score: 0.55 }] }, { x: 0.5, y: 0.5, r: 0.1, label: RIGHT })).toBe(true);
  });

  it('cropHasExpected: a hand at the expected point (crop units)', () => {
    const lm = fist(128, 128, 30).map((p) => ({ x: (p.x * size.width) / 256, y: (p.y * size.height) / 256, z: p.z }));
    expect(cropHasExpected({ landmarks: [lm] }, { x: 0.5, y: 0.5, r: 0.1 })).toBe(true);
    expect(cropHasExpected({ landmarks: [lm] }, { x: 0.8, y: 0.5, r: 0.1 })).toBe(false);
    expect(cropHasExpected({ landmarks: [] }, { x: 0.5, y: 0.5, r: 0.1 })).toBe(false);
  });
});

describe('BagHandTracker: the bag\'s scale from the hand ("lỗi kích thước")', () => {
  it('the palm size does not change as the hand turns in depth', () => {
    const ref = palmPx(fist(600, 400, 60).map((p) => ({ x: p.x * 1280, y: p.y * 720, z: p.z * 1280 })));
    for (const deg of [20, 40, 60]) {
      const v = palmPx(fist(600, 400, 60, (deg * Math.PI) / 180).map((p) => ({ x: p.x * 1280, y: p.y * 720, z: p.z * 1280 })));
      expect(Math.abs(v / ref - 1)).toBeLessThan(0.02);
    }
  });

  it('learns the palm size from the body while seen front-on, then scales the bag from the hand alone', () => {
    const tr = new BagHandTracker({ side: 'right' });
    const hint = { hand: { x: 800, y: 500 }, ok: true, ppm: 500, fresh: true, frontal: true, hipsOk: true, hipY: 420 };
    let out;
    for (let k = 0; k < 150; k++) out = step(tr, k * 33, result({ lm: fist(800, 500, 60), label: RIGHT, score: 0.9 }), hint);
    expect(out.ppm / 500).toBeGreaterThan(0.97);
    expect(out.ppm / 500).toBeLessThan(1.03);
    // Side-on, no body: the same hand gives the same scale.
    out = step(tr, 150 * 33, result({ lm: fist(800, 500, 60, 1), label: RIGHT, score: 0.9 }), null);
    expect(Math.abs(out.ppm / 500 - 1)).toBeLessThan(0.03);
  });

  it('before any calibration: an average palm', () => {
    const tr = new BagHandTracker({ side: 'right' });
    const out = step(tr, 0, result({ lm: fist(800, 500, 60), label: RIGHT, score: 0.9 }), { hand: { x: 800, y: 500 }, ok: true, ppm: 500, fresh: true, frontal: true });
    expect(out.ppm).toBeCloseTo(palmPx(out.image) / PALM_M, 3);
  });
});

describe('BagHandTracker: the hand before the pose of its frame (worker sends it first)', () => {
  // A hand swung sideways ~1.5 m/s that turns back at frame 10; the pose
  // model's hand point 20 px above the fist on every frame. (At a steady
  // speed a one-frame-old pose cancels out; it shows where the swing turns.)
  const at = (k) => ({ x: k <= 10 ? 400 + 25 * k : 650 - 25 * (k - 10), y: 450 });
  const poseAt = (k) => ({ hand: { x: at(k).x, y: at(k).y - 20 }, ok: true, ppm: 500, fresh: true, frontal: true });
  const det = (k) => ({ full: result({ lm: fist(at(k).x, at(k).y, 60), label: RIGHT, score: 0.95 }), size });
  const MISS = 12; // the hand model misses this frame (motion blur): the bag follows the pose hand + offset

  function run(order) {
    const tr = new BagHandTracker({ side: 'right' });
    let out;
    for (let k = 0; k <= MISS; k++) {
      const d = k === MISS ? { full: null, size } : det(k);
      const t = k * 33;
      if (order === 'pose first') out = tr.update(d, poseAt(k), t);
      else if (order === 'last frame\'s pose') out = tr.update(d, k ? poseAt(k - 1) : null, t); // the bug
      else {
        out = tr.updateEarly(d, t);
        if (out === undefined) out = tr.update(d, poseAt(k), t);
        else tr.attachPose(poseAt(k), t);
      }
    }
    return { state: out?.state, err: Math.hypot(grip(out).x - at(MISS).x, grip(out).y - at(MISS).y) };
  }

  it('through a miss the bag stays on the hand, as with the pose first', () => {
    const ref = run('pose first');
    expect(ref.state).toBe('pose');
    expect(ref.err).toBeLessThan(3);
    const early = run('early');
    expect(early.state).toBe('pose');
    expect(early.err).toBeLessThan(3);
  });

  it('(the bug) a pose one frame old puts the bag off the hand where the swing turns', () => {
    expect(run('last frame\'s pose').err).toBeGreaterThan(20);
  });

  it('takes nothing it would not follow: no track, or a hand outside the gate', () => {
    const tr = new BagHandTracker({ side: 'right' });
    expect(tr.updateEarly(det(0), 0)).toBeUndefined();
    expect(tr.track).toBeNull();
    tr.update(det(0), poseAt(0), 0);
    const before = { ...tr.track.p };
    const far = { full: result({ lm: fist(1100, 200, 60), label: RIGHT, score: 0.95 }), size };
    expect(tr.updateEarly(far, 33)).toBeUndefined();
    expect(tr.track.p).toEqual(before);
    expect(tr.updateEarly(det(1), 33)?.state).toBe('seen');
  });

  it('attachPose only for the frame it took (a later pose is ignored)', () => {
    const tr = new BagHandTracker({ side: 'right' });
    tr.update(det(0), poseAt(0), 0);
    tr.updateEarly(det(1), 33);
    const off = tr.track.poseOff;
    tr.attachPose(poseAt(5), 66); // another frame's
    expect(tr.track.poseOff).toEqual(off);
  });
});
