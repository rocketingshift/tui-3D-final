import { describe, it, expect } from 'vitest';
import { PosePacer } from '../src/tryon/pacing.js';

/**
 * Simulates the worker loop: a camera frame every cameraMs, one frame in
 * flight, a pose frame costs poseMs + handMs, a skipped one handMs.
 * Returns frames done per second and the pose frames per second.
 */
function simulate({ cameraFps, poseMs, handMs, pacer, secs = 10, handPlanned = true }) {
  const cameraMs = 1000 / cameraFps;
  let t = 0;
  let done = 0;
  let poses = 0;
  let maxSkipRun = 0;
  let run = 0;
  let last = -1;
  while (t < secs * 1000) {
    // the newest camera frame, or wait for the next one if that was taken
    let idx = Math.floor(t / cameraMs);
    if (idx <= last) {
      idx = last + 1;
      t = idx * cameraMs;
    }
    last = idx;
    const skip = pacer ? pacer.skip({ cameraMs, handPlanned }) : false;
    const cost = skip ? handMs : poseMs + handMs;
    t += cost;
    done++;
    if (skip) {
      run++;
      maxSkipRun = Math.max(maxSkipRun, run);
    } else {
      run = 0;
      poses++;
      pacer?.measured(cost);
    }
  }
  return { fps: done / secs, poseFps: poses / secs, maxSkipRun };
}

describe('pose pacing with a fast camera', () => {
  const laptop = { poseMs: 14, handMs: 7 };

  it('a 60 fps camera: every frame done (pose + hand on each could not keep up)', () => {
    const before = simulate({ cameraFps: 60, ...laptop });
    expect(before.fps).toBeLessThan(50); // the bug: each frame waits for pose + hand (21 ms > 16.7)
    const after = simulate({ cameraFps: 60, ...laptop, pacer: new PosePacer() });
    expect(after.fps).toBeGreaterThan(59);
    expect(after.poseFps).toBeGreaterThan(29); // the body still at the rate of a 30 fps camera
  });

  it('a 30 fps camera keeps the pose on every frame (there is time for it)', () => {
    const r = simulate({ cameraFps: 30, ...laptop, pacer: new PosePacer() });
    expect(r.poseFps).toBeCloseTo(r.fps, 5);
  });

  it('never skips the pose twice in a row', () => {
    const r = simulate({ cameraFps: 60, poseMs: 40, handMs: 10, pacer: new PosePacer() });
    expect(r.maxSkipRun).toBe(1);
    expect(r.poseFps).toBeGreaterThan(r.fps * 0.45);
  });

  it('no hand to follow: the pose on every frame', () => {
    const r = simulate({ cameraFps: 60, ...laptop, pacer: new PosePacer(), handPlanned: false });
    expect(r.poseFps).toBeCloseTo(r.fps, 5);
  });

  it('unknown camera rate: never skips', () => {
    const p = new PosePacer();
    p.measured(30);
    expect(p.skip({ cameraMs: NaN, handPlanned: true })).toBe(false);
    expect(p.skip({ cameraMs: 0, handPlanned: true })).toBe(false);
  });
});

describe('pose pacing with a 30 fps camera', () => {
  it('never skips the pose, even when frames are slow (whole-frame hand search after a miss)', () => {
    const p = new PosePacer();
    p.measured(40);
    for (let k = 0; k < 10; k++) expect(p.skip({ cameraMs: 1000 / 30, handPlanned: true })).toBe(false);
  });
});
