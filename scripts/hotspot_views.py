"""Test a fixed, two-view hotspot rescue rule on simulated false-color IR.

Compare the deployed v1 threshold with CNN predictions on a brighter and darker
view of each module. This measures only v1 and its additions on cached proposals.
"""
import cv2
import numpy as np
import torch

from pvvlm.hotdot import blob_scores
from hotspot_residual_cv import validation_frames
from pvvlm.official_score import evaluate
from pvvlm.modules import module_inputs
from pvvlm.sitecls import load, site_scores


def scores(image, objects, weights):
    polys = [o["points"] for o in objects]
    original = site_scores(image, polys, weights)
    gray = image.astype(np.float32).mean(axis=2) / 255
    variants = [site_scores(255 * gray ** gamma, polys, weights) for gamma in (0.5, 2)]
    return original, np.minimum(*variants)


def zoom_scores(image, objects, weights):
    """Run the same CNN on four overlapping views to resolve smaller defects."""
    if not objects:
        return np.empty(0)
    x = torch.from_numpy(module_inputs(image, [o["points"] for o in objects]))
    model = load(weights)
    scores = []
    with torch.inference_mode():
        for top, left in ((0, 0), (0, 12), (20, 0), (20, 12)):
            view = x[:, :, top:top + 60, left:left + 36]
            resized = torch.nn.functional.interpolate(view, size=(80, 48), mode="bilinear", align_corners=False)
            scores.append(torch.sigmoid(model(resized)).numpy())
    return np.max(scores, axis=0)


def main():
    weights = "cache/weights/site_cls_v1.pt"
    torch.set_num_threads(3)
    for f in range(4):
        gt = {}
        base, extra, zoomed, confirmed = {}, {}, {}, {}
        for k, truth, objs, color in validation_frames(f):
            gt[k] = [o for o in truth if o["label"] == "hotspot"]
            p, consensus = scores(color, objs, weights)
            chosen = (p >= 0.7) | np.array([o["label"] == "hotspot" for o in objs], dtype=bool)
            zoom = zoom_scores(color, objs, weights)
            corroborated = np.zeros(len(objs), dtype=bool)
            if len(objs) >= 40:
                gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
                blob = blob_scores(gray, [o["points"] for o in objs])
                corroborated = (blob >= 2) & (p >= 0.2)
            for output, mask in ((confirmed, chosen | corroborated), (base, chosen), (extra, chosen | (consensus >= 0.9)),
                                 (zoomed, chosen | ((zoom >= 0.95) & (p >= 0.2)))):
                output[k] = [dict(o, label="hotspot") for o, keep in zip(objs, mask) if keep]
        for name, result in (("base", base), ("two_view", extra), ("zoom", zoomed), ("corroborated", confirmed)):
            print(f, name, evaluate(gt, result)["per_class"]["hotspot"], flush=True)


if __name__ == "__main__":
    main()
