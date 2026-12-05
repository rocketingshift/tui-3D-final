// Body-part segmentation of the arms (BodyPix, ResNet50), for the arm cut-out.
//
// Why: the arm matte learned the arm's colours from the capsule around the
// tracked joints. When the joints sit beside the arm (turned ~30°, arm at the
// body's edge) it learned the background instead, pasted it onto the bag and
// left the real arm under it (user's iPhone clip 21:18). BodyPix says which
// pixels are arm from the image itself. On the 16 reference frames: edge
// 7.5 -> 4.5 px, pasted 0.86 -> 0.46 %.
//
// Cost: a ~45 MB model (quantBytes 2; ResNet50 stride 16, from the tfjs model
// CDN) and a heavy network. It runs beside the camera loop, never blocking it:
// a new camera frame starts a run only when the previous run is done, and the
// matte uses the latest mask (the colour model and the guided filter then find
// the edge in the current frame's pixels; the mask is only the prior).
// Opt-in: ?arms=parts (?parts=full|medium|low sets BodyPix's internal resolution;
// MobileNet at 'medium' missed more arm: 8.9 px vs 7.5 at 'full' on the 16 refs).

const ARM_PARTS = new Set([2, 3, 4, 5, 6, 7, 8, 9, 10, 11]); // upper arms, lower arms, hands (both sides)

export class ArmParts {
  constructor({ resolution = 'full', model = 'mobile' } = {}) {
    this.resolution = resolution;
    // 'mobile': MobileNetV1 0.75 (~2.5 MB, fits an iPhone); 'resnet': ResNet50
    // (~45 MB download, ~90 MB on the GPU: Safari on the user's iPhone crashed).
    this.model = model;
    this.net = null;
    this.state = 'off'; // off | loading | ready | failed
    this.busy = false;
    this.latest = null; // { mask: Uint8Array (1 = arm), width, height, at }
    this.ms = null; // last run time
    this.error = null;
  }

  async load() {
    if (this.state !== 'off') return;
    this.state = 'loading';
    if (this.model === 'skin') return this.loadSkin();
    try {
      const tf = await import('@tensorflow/tfjs-core');
      await import('@tensorflow/tfjs-backend-webgl');
      await import('@tensorflow/tfjs-converter');
      const bodyPix = await import('@tensorflow-models/body-pix');
      await tf.setBackend('webgl');
      await tf.ready();
      this.net = await bodyPix.load(
        this.model === 'resnet'
          ? { architecture: 'ResNet50', outputStride: 16, quantBytes: 2 }
          : { architecture: 'MobileNetV1', outputStride: 16, multiplier: 0.75, quantBytes: 2 },
      );
      this.tf = tf;
      this.state = 'ready';
    } catch (e) {
      this.error = String(e?.message || e);
      this.state = 'failed';
    }
  }

  /**
   * MediaPipe selfie_multiclass_256x256 (16 MB): body skin vs clothes vs
   * background. Small and fast enough to run on every camera frame, on the
   * same frame (no lag, unlike BodyPix beside the loop: "lags, everything
   * stutters" on the user's laptop). Arm = body skin (class 2); a sleeve is
   * clothes, so long sleeves fall back to the colour matte (see armMatte parts).
   */
  async loadSkin() {
    try {
      const { ImageSegmenter } = await import('@mediapipe/tasks-vision');
      const { visionFileset } = await import('./pose.js');
      const fileset = await visionFileset();
      const url = 'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite';
      const make = (delegate) => ImageSegmenter.createFromOptions(fileset, { baseOptions: { modelAssetPath: url, delegate }, runningMode: 'VIDEO', outputConfidenceMasks: false, outputCategoryMask: true });
      this.net = await make('GPU').catch(() => make('CPU'));
      this.state = 'ready';
    } catch (e) {
      this.error = String(e?.message || e);
      this.state = 'failed';
    }
  }

  /**
   * Skin mask of this frame, synchronously. `det` is the (smaller) detection
   * copy of the frame; the mask keeps det's size and is mapped to the frame.
   */
  segmentSkin(det, frameW, frameH, timestamp) {
    if (this.state !== 'ready') return;
    const t0 = performance.now();
    try {
      const res = this.net.segmentForVideo(det, timestamp);
      const m = res.categoryMask; // one class per pixel; 2 = body skin
      if (m) {
        const w = m.width, h = m.height;
        const f = m.getAsUint8Array();
        const mask = new Uint8Array(w * h);
        for (let i = 0; i < w * h; i++) mask[i] = f[i] === 2 ? 1 : 0;
        this.latest = { mask, width: w, height: h, frameW, frameH, at: performance.now() };
      }
      res.close?.();
      this.ms = performance.now() - t0;
    } catch (e) {
      this.error = String(e?.message || e);
    }
  }

  /** Start a run on this frame if none is running (never waits). */
  run(source, width, height) {
    if (this.state !== 'ready' || this.busy) return;
    this.segment(source, width, height).catch(() => {});
  }

  /** Segment one frame; resolves when `latest` holds its arm mask. Copies the frame (the caller reuses its canvas). */
  async segment(source, width, height) {
    this.busy = true;
    try {
      const c = (this.copy ||= document.createElement('canvas'));
      if (c.width !== width || c.height !== height) {
        c.width = width;
        c.height = height;
      }
      c.getContext('2d').drawImage(source, 0, 0, width, height);
      const t0 = performance.now();
      const res = await this.net.segmentPersonParts(c, { internalResolution: this.resolution, segmentationThreshold: 0.5, maxDetections: 1 });
      const n = width * height;
      const mask = new Uint8Array(n);
      const d = res.data;
      if (d && d.length === n) for (let i = 0; i < n; i++) mask[i] = ARM_PARTS.has(d[i]) ? 1 : 0;
      this.latest = { mask, width, height, frameW: width, frameH: height, at: performance.now() };
      this.ms = performance.now() - t0;
      this.memMB = this.tf.memory().numBytes / 1e6; // tensors held (weights + leaks would grow this)
    } catch (e) {
      this.error = String(e?.message || e);
    } finally {
      this.busy = false;
    }
  }
}

/**
 * The arm mask sampled on a matte grid (scale s, box `small` in grid pixels),
 * as 0/1 floats. Null when there is no mask for this frame size.
 */
export function partsOnGrid(latest, small, s, frame) {
  if (!latest || latest.frameW !== frame.width || latest.frameH !== frame.height) return null;
  const { mask, width, height } = latest;
  const kx = width / frame.width, ky = height / frame.height; // the mask may be smaller than the frame
  const out = new Float32Array(small.w * small.h);
  for (let y = 0; y < small.h; y++) {
    const fy = Math.min(height - 1, Math.max(0, Math.floor(((small.y + y + 0.5) / s) * ky)));
    for (let x = 0; x < small.w; x++) {
      const fx = Math.min(width - 1, Math.max(0, Math.floor(((small.x + x + 0.5) / s) * kx)));
      out[y * small.w + x] = mask[fy * width + fx];
    }
  }
  return out;
}
