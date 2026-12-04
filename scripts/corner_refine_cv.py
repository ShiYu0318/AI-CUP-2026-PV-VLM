"""Compare subpixel image-corner refinement with fixed linefit detections on official folds."""
import json
from pathlib import Path

import cv2
from pvvlm.corners import refine_corners

from pvvlm.official_score import evaluate
from pvvlm.postprocess import build


def score(fold):
    root = Path(f"cache/ocv/of{fold}/orig")
    gt = json.loads((root / "gt.json").read_text())

    def read(name):
        return {Path(k).stem: v for k, v in json.loads((root / "lf" / name).read_text()).items()}

    pred = read("pred_ad.json")
    widths = {k: cv2.imread(str(root / f"{k}.jpg"), cv2.IMREAD_GRAYSCALE).shape[1] for k in pred}
    sub = build(pred, read("pred768.json"), widths,
                pair_of=lambda k: ("IR" if k.startswith("EO") else "EO") + k[2:],
                modality_of=lambda k: k[:2])
    for mode in ("base", "refined", "large_only"):
        candidate = {}
        if mode != "base":
            for k, objs in sub.items():
                gray = cv2.imread(str(root / f"{k}.jpg"), cv2.IMREAD_GRAYSCALE)
                candidate[k] = []
                for o in objs:
                    points = o["points"]
                    if o["label"] in ("solar_panel", "crack"):
                        points = refine_corners(gray, points, 100 if mode == "large_only" else 0)
                    candidate[k].append(dict(o, points=points))
        metrics = evaluate(gt, candidate if candidate else sub)["per_class"]
        print(fold, mode, {k: round(metrics[k]["F1"], 6) for k in ("solar_panel", "crack")}, flush=True)


if __name__ == "__main__":
    for f in range(4):
        score(f)
