import { describe, it, expect } from 'vitest';
import { maskToAlpha } from '../src/tryon/maskAlpha.js';

describe('maskToAlpha (person mask, main thread or vision worker)', () => {
  it('sharpens the probability edge: <=0.3 clear, >=0.7 solid, smooth between', () => {
    const { alpha } = maskToAlpha(new Float32Array([0, 0.3, 0.5, 0.7, 1]), 5, 1);
    expect([...alpha]).toEqual([0, 0, 128, 255, 255]);
  });

  it('scales down to ~320 px on the long side', () => {
    const m = maskToAlpha(new Float32Array(640 * 360).fill(1), 640, 360);
    expect([m.w, m.h]).toEqual([320, 180]);
    expect(m.alpha.length).toBe(320 * 180);
    expect(m.alpha.every((v) => v === 255)).toBe(true);
  });
});

import { bagDrawBox } from '../src/tryon/bagComposite.js';

describe('bagDrawBox (draw the bag layers in its box only)', () => {
  const frame = { width: 1280, height: 720 };
  it('covers the bag, its anti-aliasing and half the blur streak each way, in whole pixels', () => {
    const b = bagDrawBox({ x: 100.4, y: 50.6, w: 200.2, h: 100 }, { dx: -20, dy: 6 }, frame);
    expect(b).toEqual({ x: 100.4 - 14 | 0, y: Math.floor(50.6 - 7), w: Math.ceil(300.6 + 14) - Math.floor(86.4), h: Math.ceil(150.6 + 7) - Math.floor(43.6) });
  });
  it('clips to the frame; empty off screen; null when the bag box is unknown', () => {
    expect(bagDrawBox({ x: -50, y: 700, w: 100, h: 100 }, null, frame)).toEqual({ x: 0, y: 696, w: 54, h: 24 });
    expect(bagDrawBox({ x: 2000, y: 0, w: 100, h: 100 }, null, frame)).toEqual({ x: 0, y: 0, w: 0, h: 0 });
    expect(bagDrawBox(null, null, frame)).toBeNull();
  });
});
