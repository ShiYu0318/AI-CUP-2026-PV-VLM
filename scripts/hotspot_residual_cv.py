"""Evaluate an IR module classifier on the four official held-out groups of scenes.

Run from the project root with .venv-repro/bin/python scripts/hotspot_residual_cv.py.
Requires official_cv.py's palette pred_ad.json and orig images for every fold.
Training uses annotated polygons only outside the evaluation fold. Evaluation uses
fixed detector proposals; their coordinates come from the palette-roundtrip view,
and the classifier sees a BT.601 simulation of the same underlying image.
"""
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from pvvlm.hotdot import blob_scores
from pvvlm.geometry import iou
from pvvlm.modules import rectify_module
from pvvlm.official_score import evaluate
from synth_anomaly import palette_bt601


def features(gray, objects):
    polys = [o["points"] for o in objects]
    lum = gray.astype(np.float32)
    crops = np.stack([rectify_module(lum, p) for p in polys])
    center = np.median(crops, axis=(1, 2))
    residual = crops - center[:, None, None]
    template = np.median(residual, axis=0) if len(crops) >= 4 else 0
    columns = [blob_scores(gray, polys), center - np.median(center)]
    for view in (residual, residual - template):
        for sigma in (1, 3, 6):
            smooth = np.stack([cv2.GaussianBlur(v, (0, 0), sigma) for v in view])
            inside = smooth[:, 4:-4, 4:-4]
            peak = inside.max(axis=(1, 2))
            columns.extend((peak, peak - np.median(peak), inside.mean(axis=(1, 2))))
    return np.column_stack(columns)


def proposals(detections):
    hot = [d["q"] for d in detections if d.get("k") == 2 and d["c"] >= 0.25]
    panels = [d["q"] for d in detections if d.get("k", 0) == 0 and d["c"] >= 0.5
              and all(iou(d["q"], p) <= 0.5 for p in hot)]
    return ([{"label": "hotspot", "points": p} for p in hot]
            + [{"label": "solar_panel", "points": p} for p in panels])


def validation_frames(fold, *, color=True):
    """Yield the same detector proposals and false-color simulation for all ablations."""
    root = Path("cache/ocv") / f"of{fold}"
    truth = json.loads((root / "palette/gt.json").read_text())
    pred = {Path(k).stem: v for k, v in json.loads((root / "palette/pred_ad.json").read_text()).items()}
    for key, objects in sorted(truth.items()):
        if not key.startswith("IR_"):
            continue
        seed = int(key.rsplit("_", 1)[1])
        img = cv2.imread(str(root / "orig" / f"{key}.jpg"))
        view = palette_bt601(img, np.random.default_rng(seed), return_color=color)
        yield key, objects, proposals(pred[key]), view


def read_fold(fold):
    gt, rows, labels, frames = {}, [], [], []
    for k, truth, objs, view in validation_frames(fold, color=False):
        gt[k] = truth
        gray = view[..., 0]
        if truth:
            rows.append(features(gray, truth))
            labels.extend(o["label"] == "hotspot" for o in truth)
        frames.append((k, objs, features(gray, objs) if objs else None))
    print(f"Prepared fold {fold}: {len(gt)} IR images", flush=True)
    return np.vstack(rows), np.array(labels), gt, frames


def fit_model(rows, labels):
    model = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=7, l2_regularization=2, random_state=43)
    return model.fit(np.vstack(rows), np.concatenate(labels))


def main():
    folds = [read_fold(f) for f in range(4)]
    for f, (_, _, gt, frames) in enumerate(folds):
        train = [v for j, v in enumerate(folds) if j != f]
        model = fit_model([v[0] for v in train], [v[1] for v in train])
        truth = {k: [o for o in objs if o["label"] == "hotspot"] for k, objs in gt.items()}
        preds = {name: {} for name in ("detector", "blob_add2", "residual", "residual_add")}
        for key, objects, x in frames:
            base = np.array([o["label"] == "hotspot" for o in objects], dtype=bool)
            new = model.predict_proba(x)[:, 1] >= 0.5 if objects else base
            blob = x[:, 0] >= 2 if objects else base
            masks = (base, base | blob, new, base | new)
            for dest, mask in zip(preds.values(), masks):
                dest[key] = [dict(o, label="hotspot") for o, selected in zip(objects, mask) if selected]
        for name, subset in preds.items():
            score = evaluate(truth, subset)["per_class"]["hotspot"]
            print(f"fold {f} {name:14s} F1 {score['F1']:.4f} P {score['P']:.4f} "
                  f"R {score['R']:.4f} GT {score['n_gt']} selected {score['n_pred']}", flush=True)


if __name__ == "__main__":
    main()
