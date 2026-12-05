// Main-thread side of vision.worker.js: the pose and hand models in a Web Worker.
//
// Why: detectForVideo blocks its thread until the GPU is done (a synchronous
// read-back). On the main thread that wait was ~60 % of all main-thread time
// in hand carry (laptop profile 2026-12-03), so drawing waited on the models
// and the models waited on drawing. In the worker the two overlap: the worker
// detects frame N+1 while the page draws frame N.
//
// Needs module workers + WebGL in OffscreenCanvas (Chrome, Safari 17+,
// Firefox). If anything fails, init() rejects and the page keeps the
// main-thread models.
import { wasmBaseUrl, poseModelUrl, POSE_OPTIONS } from './pose.js';
import { handModelUrl, HAND_OPTIONS, HAND_FULL_OPTIONS } from './handTracking.js';

export class VisionWorker {
  constructor() {
    this.worker = null;
    this.calls = new Map();
    this.nextId = 1;
    this.modelName = null;
    this.delegate = null;
    this.handState = 'off'; // off | loading | ready | failed
    this.busy = false;
  }

  static supported() {
    return typeof Worker !== 'undefined' && typeof OffscreenCanvas !== 'undefined' && typeof createImageBitmap === 'function'
      && !!new OffscreenCanvas(1, 1).getContext('webgl2');
  }

  call(type, payload, transfer = [], onEarly = null) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.calls.set(id, { resolve, reject, onEarly });
      this.worker.postMessage({ id, type, payload }, transfer);
    });
  }

  async init(timeoutMs = 15000) {
    if (!VisionWorker.supported()) throw new Error('no worker / OffscreenCanvas WebGL2');
    this.worker = new Worker(new URL('./vision.worker.js', import.meta.url), { type: 'module' });
    this.worker.onmessage = ({ data: { id, result, error, early } }) => {
      const c = this.calls.get(id);
      if (!c) return;
      if (early) {
        c.onEarly?.(early);
        return;
      }
      this.calls.delete(id);
      if (error) c.reject(new Error(error));
      else c.resolve(result);
    };
    this.worker.onerror = (e) => {
      for (const c of this.calls.values()) c.reject(new Error(e.message || 'worker error'));
      this.calls.clear();
    };
    const [wasmBase, poseUrl] = await Promise.all([wasmBaseUrl(), poseModelUrl()]);
    const timeout = new Promise((_, reject) => setTimeout(() => reject(new Error('vision worker init timed out')), timeoutMs));
    try {
      const r = await Promise.race([this.call('init', { wasmBase, poseUrl, poseOptions: POSE_OPTIONS }), timeout]);
      this.delegate = r.delegate;
      this.gpu = r.gpu || null; // GPU the models run on (debug panel)
      this.modelName = poseUrl.includes('_full') ? 'full' : 'lite';
      return this;
    } catch (err) {
      this.close();
      throw err;
    }
  }

  loadHand() {
    if (this.handState !== 'off') return;
    this.handState = 'loading';
    handModelUrl()
      .then((handUrl) => this.call('loadHand', { handUrl, handOptions: HAND_OPTIONS, handFullOptions: HAND_FULL_OPTIONS }))
      .then(() => (this.handState = 'ready'), (err) => {
        this.handState = 'failed';
        console.warn('Hand model failed to load in the worker', err);
      });
  }

  /**
   * @param frame  ImageBitmap for the pose model (transferred)
   * @param crop   ImageBitmap of the hand crop, or null (transferred)
   * @param full   the hand model on the whole frame: 'always' | 'ifMissed' (the crop has no hand at `expect`) | false
   * @param expect where the crop should have the hand, in crop units {x, y, r} (BagHandTracker.plan)
   * @param skipPose the hand only on this frame (PosePacer)
   * @param onHand   called with { hand, handFull, ms } as soon as the hand is done, before the pose (not when skipPose)
   * @returns { landmarks, worldLandmarks, mask: {w,h,alpha} | null, hand, handFull: handResult() | null, ms, poseSkipped }
   */
  async detect(frame, crop, t, wantMask, full = false, expect = null, skipPose = false, onHand = null) {
    this.busy = true;
    try {
      return await this.call('detect', { frame, crop, t, wantMask, full, expect, skipPose }, crop ? [frame, crop] : [frame], onHand);
    } finally {
      this.busy = false;
    }
  }

  close() {
    this.worker?.terminate();
    this.worker = null;
  }
}
