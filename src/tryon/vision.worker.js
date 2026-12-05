// The vision models off the main thread (MediaPipe's own advice for live video:
// detectForVideo blocks its thread while it waits for the GPU).
//
// The main thread sends a frame (ImageBitmap, already scaled for the pose
// model) plus, in hand carry, a 256 px crop around the hand and what to do on
// the whole frame (BagHandTracker.plan); this worker runs the pose model,
// reads the person mask, runs the hand model and posts plain arrays back.
// While it works, the main thread draws the previous frame.
import { FilesetResolver, PoseLandmarker, HandLandmarker } from '@mediapipe/tasks-vision';
import { maskToAlpha } from './maskAlpha.js';
import { handResult, wholeFrameNeeded } from './bagHand.js';

let fileset = null;
let pose = null;
let hand = null;
let handFull = null; // the fallback on the whole frame (both hands)
let handLoading = null;
let lastT = 0;
let lastHandT = 0;
let lastFullT = 0;

let moduleFactory = null;
let gpuName = null;

// A WebGL2 canvas asking for the fast GPU: on a laptop with two GPUs the
// browser may then run the models on the discrete one (a hint: Safari/macOS
// and Chrome on macOS follow it; Chrome on Windows may need the user's
// Windows graphics setting). MediaPipe reuses the context it finds.
function gpuCanvas() {
  const c = new OffscreenCanvas(1, 1);
  const gl = c.getContext('webgl2', { powerPreference: 'high-performance' });
  if (!gl) return undefined;
  if (!gpuName) {
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    gpuName = ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  }
  return c;
}

async function create(Task, url, options) {
  // MediaPipe clears self.ModuleFactory after building a task and re-imports
  // the loader for the next one; in a module worker that import is cached and
  // does not run again ("ModuleFactory not set." for the 2nd model). Keep our
  // own reference and put it back before each task.
  moduleFactory ||= (await import(/* @vite-ignore */ fileset.wasmLoaderPath)).default;
  const make = (delegate) => {
    self.ModuleFactory = moduleFactory;
    return Task.createFromOptions(fileset, { baseOptions: { modelAssetPath: url, delegate }, ...options, ...(delegate === 'GPU' ? { canvas: gpuCanvas() } : {}) });
  };
  try {
    return { task: await make('GPU'), delegate: 'GPU' };
  } catch {
    return { task: await make('CPU'), delegate: 'CPU' };
  }
}

const plain = (list) => list.map((p) => ({ x: p.x, y: p.y, z: p.z, visibility: p.visibility }));

async function onInit({ wasmBase, poseUrl, poseOptions }) {
  // true: the ES-module build of the WASM loader (a module worker has no importScripts).
  fileset = await FilesetResolver.forVisionTasks(wasmBase, true);
  const r = await create(PoseLandmarker, poseUrl, poseOptions);
  pose = r.task;
  return { delegate: r.delegate, gpu: gpuName };
}

function onLoadHand({ handUrl, handOptions, handFullOptions }) {
  handLoading ||= (async () => {
    const r = await create(HandLandmarker, handUrl, handOptions);
    hand = r.task;
    handFull = (await create(HandLandmarker, handUrl, handFullOptions)).task;
    return { delegate: r.delegate };
  })();
  return handLoading;
}

/**
 * The hand first, posted at once (early), then the pose on the same frame:
 * the page draws the hand's frame while the pose runs, so the bag follows the
 * hand ~a pose model sooner and the frames come at a steadier pace.
 * skipPose (PosePacer): the hand only, this frame.
 */
function onDetect({ frame, crop, t, wantMask, full = false, expect = null, skipPose = false }, early) {
  const out = { landmarks: null, worldLandmarks: null, mask: null, hand: null, handFull: null, ms: {}, poseSkipped: skipPose };
  const ts = Math.max(lastT + 1, Math.round(t));
  lastT = ts;
  let t0 = performance.now();
  // Hand carry: the crop, then the whole frame (both hands) when there is
  // nothing to crop around or the crop missed the hand. With or without a body:
  // the hand is followed by itself (bagHand.js).
  if (hand && (crop || full)) {
    if (crop) {
      const th = Math.max(lastHandT + 1, ts);
      lastHandT = th;
      out.hand = handResult(hand.detectForVideo(crop, th));
      out.ms.crop = performance.now() - t0;
    }
    if (handFull && wholeFrameNeeded({ full, expect }, out.hand)) {
      const t1 = performance.now();
      const tf = Math.max(lastFullT + 1, ts);
      lastFullT = tf;
      out.handFull = handResult(handFull.detectForVideo(frame, tf));
      out.ms.full = performance.now() - t1;
    }
    out.ms.hand = performance.now() - t0;
    if (!skipPose) early?.({ hand: out.hand, handFull: out.handFull, ms: { ...out.ms } });
  }
  crop?.close();
  if (!skipPose) {
    t0 = performance.now();
    const res = pose.detectForVideo(frame, ts);
    out.ms.pose = performance.now() - t0;
    try {
      const lm = res.landmarks?.[0];
      if (lm) {
        out.landmarks = plain(lm);
        out.worldLandmarks = res.worldLandmarks?.[0] ? plain(res.worldLandmarks[0]) : null;
        const m = res.segmentationMasks?.[0];
        if (m && wantMask) {
          t0 = performance.now();
          out.mask = maskToAlpha(m.getAsFloat32Array(), m.width, m.height);
          out.ms.mask = performance.now() - t0;
        }
      }
    } finally {
      res.close?.();
    }
  }
  frame.close();
  return out;
}

const handlers = { init: onInit, loadHand: onLoadHand, detect: onDetect };

self.onmessage = async ({ data: { id, type, payload } }) => {
  try {
    const result = await handlers[type](payload, (part) => self.postMessage({ id, early: part }));
    const transfer = result?.mask ? [result.mask.alpha.buffer] : [];
    self.postMessage({ id, result }, transfer);
  } catch (err) {
    payload?.frame?.close?.();
    payload?.crop?.close?.();
    self.postMessage({ id, error: String(err?.message || err) });
  }
};
