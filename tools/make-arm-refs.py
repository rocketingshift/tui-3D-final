"""Dev tool (not shipped): reference arm masks for the arm-edge test.

Uses SAM 2 (facebook/sam2.1-hiera-large via transformers) prompted with points
along each arm from the MediaPipe landmarks written by tools/export-frames.mjs.
Needs a venv with torch, transformers, pillow, numpy (see the plan, Task 1).

Usage: python tools/make-arm-refs.py <framesDir> <outDir> [t1,t2,...]
Writes <outDir>/<t>.png (R = person's right arm, G = person's left arm, 0/255)
and <outDir>/overlay_<t>.jpg for checking by eye.

Per-frame fixes go in OVERRIDES: extra positive/negative points in image pixels.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import Sam2Model, Sam2Processor

# side -> MediaPipe indices: shoulder, elbow, wrist, index, pinky
SIDES = {"right": (12, 14, 16, 20, 18), "left": (11, 13, 15, 19, 17)}

# {"34.0": {"right": {"pos": [[x, y]], "neg": [[x, y]]}}}
OVERRIDES = {}


def px(lm, i, w, h):
    return np.array([lm[i]["x"] * w, lm[i]["y"] * h])


def seg_dist(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-9), 0, 1)
    return np.linalg.norm(p - (a + t * ab))


def arm_prompts(lm, side, w, h):
    s, e, wr, ix, pk = (px(lm, i, w, h) for i in SIDES[side])
    hand = (ix + pk) / 2
    pos = [s + 0.3 * (e - s), s + 0.7 * (e - s), e, e + 0.5 * (wr - e), wr, wr + 0.6 * (hand - wr)]
    other = "left" if side == "right" else "right"
    os_, oe, ow, oix, opk = (px(lm, i, w, h) for i in SIDES[other])
    torso = (px(lm, 11, w, h) + px(lm, 12, w, h) + px(lm, 23, w, h) + px(lm, 24, w, h)) / 4
    hipmid = (px(lm, 23, w, h) + px(lm, 24, w, h)) / 2
    chest = (px(lm, 11, w, h) + px(lm, 12, w, h)) / 2 * 0.7 + hipmid * 0.3
    navel = hipmid * 0.7 + torso * 0.3
    face = [px(lm, i, w, h) for i in (0, 7, 8, 9, 10)]
    neg_c = [torso, hipmid, chest, navel, oe, ow, (oix + opk) / 2, oe + 0.5 * (ow - oe)] + face
    # Skip negatives that lie on this arm (crossed arms cover the torso).
    width = 0.07 * np.linalg.norm(px(lm, 11, w, h) - px(lm, 12, w, h)) / 0.34 * 1.0
    segs = [(s, e), (e, wr), (wr, hand)]
    neg = [p for p in neg_c if min(seg_dist(p, a, b) for a, b in segs) > width]
    # Box around the arm's own joints: keeps SAM from spreading over all bare skin.
    pts = np.array([s, e, wr, ix, pk])
    pad = 0.06 * np.linalg.norm(px(lm, 11, w, h) - px(lm, 12, w, h)) / 0.34
    box = [float(pts[:, 0].min() - pad), float(pts[:, 1].min() - pad), float(pts[:, 0].max() + pad), float(pts[:, 1].max() + pad)]
    return pos, neg, box


def main():
    frames, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    tags = sys.argv[3].split(",") if len(sys.argv) > 3 else sorted(p.stem[3:] for p in frames.glob("lm_*.json"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-large")
    model = Sam2Model.from_pretrained("facebook/sam2.1-hiera-large").to(dev).eval()
    for tag in tags:
        d = json.loads((frames / f"lm_{tag}.json").read_text())
        img = Image.open(frames / f"f_{tag}.png").convert("RGB")
        w, h = img.size
        lm = d["image"]
        result = np.zeros((h, w, 3), np.uint8)
        overlay = np.asarray(img).astype(np.float32)
        for ch, side in ((0, "right"), (1, "left")):
            pos, neg, box = arm_prompts(lm, side, w, h)
            o = OVERRIDES.get(tag, {}).get(side, {})
            pos = pos + [np.array(p, float) for p in o.get("pos", [])]
            neg = neg + [np.array(p, float) for p in o.get("neg", [])]
            pts = [[float(p[0]), float(p[1])] for p in pos + neg]
            labels = [1] * len(pos) + [0] * len(neg)
            inputs = proc(images=img, input_points=[[pts]], input_labels=[[labels]], input_boxes=[[box]], return_tensors="pt").to(dev)
            with torch.no_grad():
                outp = model(**inputs, multimask_output=False)
            m = proc.post_process_masks(outp.pred_masks.cpu(), inputs["original_sizes"])[0][0, 0].numpy() > 0
            result[..., ch] = m * 255
            col = np.array([255, 0, 0] if side == "right" else [0, 255, 0], np.float32)
            overlay[m] = overlay[m] * 0.6 + col * 0.4
            for p, l in zip(pts, labels):
                x, y = int(p[0]), int(p[1])
                overlay[max(0, y - 5):y + 5, max(0, x - 5):x + 5] = [255, 255, 0] if l else [0, 0, 255]
        Image.fromarray(result).save(out / f"{tag}.png", optimize=True)
        Image.fromarray(overlay.clip(0, 255).astype(np.uint8)).resize((w // 2, h // 2)).save(out / f"overlay_{tag}.jpg", quality=85)
        print(tag, "right", int((result[..., 0] > 0).sum()), "left", int((result[..., 1] > 0).sum()), flush=True)


if __name__ == "__main__":
    main()
