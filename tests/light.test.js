import { describe, it, expect } from 'vitest';
import { keyLightX, measureLightSide } from '../src/tryon/bagRenderer.js';

describe('keyLightX (side of the key light from the cheeks)', () => {
  it('left cheek brighter (sample video: log ratio ~0.3) -> light from the image left, as the default', () => {
    expect(keyLightX(0.3)).toBeCloseTo(-0.81, 2);
  });
  it('right cheek brighter -> light from the right; even light -> from the front', () => {
    expect(keyLightX(-0.3)).toBeGreaterThan(0.7);
    expect(keyLightX(0)).toBeCloseTo(0, 5);
  });
  it('mirrored picture: the light is drawn from the other side', () => {
    expect(keyLightX(0.3, true)).toBeCloseTo(0.81, 2);
  });
  it('stays in range', () => {
    expect(keyLightX(5)).toBe(-1);
    expect(keyLightX(-5)).toBe(1);
  });
});

describe('measureLightSide', () => {
  const frame = { width: 640, height: 480 };
  const face = (vis, spread = 0.05) => {
    const lm = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, visibility: 1 }));
    lm[3] = { x: 0.5 - spread, y: 0.3, visibility: vis };
    lm[6] = { x: 0.5 + spread, y: 0.3, visibility: vis };
    lm[9] = { x: 0.5 - spread / 2, y: 0.4, visibility: vis };
    lm[10] = { x: 0.5 + spread / 2, y: 0.4, visibility: vis };
    return lm;
  };
  it('no reading when the face is not clearly visible (turned away) or too small', () => {
    expect(measureLightSide({ width: 640 }, face(0.3), frame)).toBeNull();
    expect(measureLightSide({ width: 640 }, face(1, 0.005), frame)).toBeNull(); // eyes 6 px apart
    expect(measureLightSide({ width: 640 }, null, frame)).toBeNull();
  });
});
