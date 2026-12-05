// Hand carry with a fast camera (60 fps): the pose model on every 2nd frame
// when a frame with the pose costs more than the camera's frame interval.
//
// The bag follows the hand, and the hand model runs on every frame; the body
// (hint for finding the hand, arm cut-out) is fine at half the rate. Without
// this a 60 fps camera gave fewer frames than a 30 fps one: the frames queued
// behind pose + hand (laptop, 2026-12-04: 26/s at 60 fps, 30/s at 30 fps).

// fastCameraMs: only a camera at 40 fps or more. At 30 fps the odd slow frame
// (the whole-frame hand search) is when the hand was missed, which is when
// the pose is needed most (it follows the hand through misses).
export const PACING = { margin: 0.9, k: 0.25, fastCameraMs: 25 };

export class PosePacer {
  constructor(tune = PACING) {
    this.tune = tune;
    this.reset();
  }

  reset() {
    this.cost = null; // ms, a frame with the pose: grabbed → result back (smoothed)
    this.skipped = false;
  }

  /** A frame that ran the pose came back after `ms`. */
  measured(ms) {
    if (!(ms >= 0)) return;
    this.cost = this.cost == null ? ms : this.cost + this.tune.k * (ms - this.cost);
  }

  /**
   * Skip the pose on this frame?
   * @param cameraMs    the camera's frame interval (1000 / its frame rate)
   * @param handPlanned the hand model runs on this frame and the hand is being followed (the bag goes on with it)
   */
  skip({ cameraMs, handPlanned }) {
    const fast = cameraMs > 0 && cameraMs <= this.tune.fastCameraMs;
    const slow = fast && this.cost != null && this.cost > cameraMs * this.tune.margin;
    // Never twice in a row: the body is at most one frame old.
    this.skipped = !!handPlanned && slow && !this.skipped;
    return this.skipped;
  }
}
