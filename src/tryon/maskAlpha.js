// The person mask (MediaPipe probability, float per pixel) as a small alpha
// image. Shared by the main thread and the vision worker (no DOM here).

/**
 * @param data  Float32Array, w*h person probabilities
 * @returns {{ w, h, alpha: Uint8ClampedArray }}  at most ~320 px on the long side
 */
export function maskToAlpha(data, w, h) {
  const k = Math.max(1, Math.ceil(Math.max(w, h) / 320)); // ~320 px is plenty for a soft mask
  const mw = Math.floor(w / k);
  const mh = Math.floor(h / k);
  const alpha = new Uint8ClampedArray(mw * mh);
  for (let y = 0; y < mh; y++) {
    const row = y * k * w;
    for (let x = 0; x < mw; x++) {
      // Sharpen the soft probability edge: a half-covered arm edge reads as a ghost.
      const v = Math.min(1, Math.max(0, (data[row + x * k] - 0.3) / 0.4));
      alpha[y * mw + x] = v * v * (3 - 2 * v) * 255;
    }
  }
  return { w: mw, h: mh, alpha };
}
