"""Infer small thermal spots with the public PV-HSD-2025 YOLOv8s-P1 checkpoint.

Use .venv-yolo for 'predict' and .venv-repro for 'score'. 'validation' renders
the seeded test-like false-color view used by hotspot_views.py. 'test' reads
the original false-color images. Coordinates refer to spots, not whole modules.
Download yolov8-p1-weights/pvhsd2025-yolov8s-p1.pt from the Hugging Face
dataset MisakaMikoto128/PV-HSD-2025 to cache/weights/ (academic use).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
WEIGHTS = Path("cache/weights/pvhsd2025-yolov8s-p1.pt")
DIGEST = "f466bcc39afeed1389df40a487398bd6ca9137dbf649642f9a557ef63ec98bca"


def sample_images(split):
    from synth_anomaly import palette_bt601

    if split == "test":
        manifest = json.loads(Path("data/test_set_lum/normalize_manifest.json").read_text())
        for name in sorted(manifest["converted"]):
            yield f"test/IR/image/{name}", cv2.imread(f"data/test_set/IR/image/{name}")
    else:
        for path in sorted(Path("cache/ocv").glob("of*/orig/IR_*.jpg")):
            image = cv2.imread(str(path))
            seed = int(path.stem.rsplit("_", 1)[1])
            yield path.stem, palette_bt601(image, np.random.default_rng(seed), return_color=True)


def predict(split, path):
    from ultralytics import YOLO
    import torch

    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("PV-HSD checkpoint digest mismatch")
    torch.set_num_threads(4)
    model = YOLO(str(WEIGHTS))
    results = {}
    for key, image in sample_images(split):
        boxes = model.predict(image, imgsz=640, device="cpu", conf=0.1, verbose=False)[0].boxes
        results[key] = boxes.data.cpu().tolist()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results))
    print(f"{len(results)} images, {sum(map(len, results.values()))} spots")


def module_scores(objects, spots):
    contours = [np.asarray(o["points"], np.float32) for o in objects]
    scores = np.zeros(len(objects))
    for x1, y1, x2, y2, probability, _ in spots:
        center = ((x1 + x2) / 2, (y1 + y2) / 2)
        distances = [cv2.pointPolygonTest(poly, center, True) for poly in contours]
        if distances and max(distances) >= 0:
            index = int(np.argmax(distances))
            scores[index] = max(scores[index], probability)
    return scores


def score(path):
    from hotspot_residual_cv import validation_frames
    from pvvlm.official_score import evaluate
    from pvvlm.sitecls import site_scores
    import torch

    torch.set_num_threads(3)
    spots = json.loads(path.read_text())
    for f in range(4):
        gt = {}
        base, external, union, gated = {}, {}, {}, {}
        for k, truth, objs, color in validation_frames(f):
            gt[k] = [o for o in truth if o["label"] == "hotspot"]
            p = site_scores(color, [o["points"] for o in objs], "cache/weights/site_cls_v1.pt")
            chosen = (p >= 0.7) | np.array([o["label"] == "hotspot" for o in objs], dtype=bool)
            confidence = module_scores(objs, spots[k])
            hot = confidence >= 0.5
            confirmed = chosen.copy()
            if len(objs) >= 40:
                detector = np.array([o["label"] == "hotspot" for o in objs])
                confirmed = detector | (p >= 0.95) | ((p >= 0.7) & (confidence >= 0.1))
                confirmed |= (p >= 0.2) & (confidence >= 0.25)
            for out, mask in ((base, chosen), (external, hot), (union, chosen | hot), (gated, confirmed)):
                out[k] = [dict(o, label="hotspot") for o, use in zip(objs, mask) if use]
        for name, subset in (("base", base), ("external", external), ("union", union), ("gated", gated)):
            print(f, name, evaluate(gt, subset)["per_class"]["hotspot"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["predict", "score"])
    parser.add_argument("--split", choices=["test", "validation"], default="validation")
    args = parser.parse_args()
    cache = Path("cache/pvhsd") / f"{args.split}.json"
    if args.command == "predict":
        predict(args.split, cache)
    elif args.split == "validation":
        score(cache)
    else:
        parser.error("Test annotations are unavailable")
