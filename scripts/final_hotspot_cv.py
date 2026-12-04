"""Compare the final two hotspot candidates on held-out detector proposals.

Use .venv-repro. Pass --stride 1 to evaluate every IR frame. The default uses
a seeded quarter of each official fold. This proxy uses fixed proposals and
the two site classifiers, not the full production detector ensemble.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hotspot_residual_cv import validation_frames
from pvvlm.official_score import evaluate
from pvvlm.sitecls import inset_scores, site_rule_scores, site_scores


def main(stride):
    rules = json.loads(Path("repro/recipes/s138.json").read_text())["hotspot_classifier"][-2:]
    both = json.loads(Path("repro/recipes/s139.json").read_text())["hotspot_classifier"][-1]
    torch.set_num_threads(3)
    total_truth = {}
    pooled = {name: {} for name in ("base", "inset", "two_models")}
    for fold in range(4):
        predictions = {name: {} for name in pooled}
        truth = {}
        keys = json.loads(Path(f"cache/ocv/of{fold}/palette/gt.json").read_text())
        keys = sorted(k for k in keys if k.startswith("IR_"))
        selected = set(np.random.default_rng(20261203 + fold).permutation(keys)[::stride])
        for key, labels, objs, color in validation_frames(fold):
            if key not in selected:
                continue
            truth[key] = [o for o in labels if o["label"] == "hotspot"]
            polys = [o["points"] for o in objs]
            original = np.array([o["label"] == "hotspot" for o in objs], dtype=bool)
            interior = original.copy()
            for rule in rules:
                score = site_scores(color, polys, rule["weights"], tta=rule.get("tta", False))
                positive = score >= rule["thr"]
                original |= positive
                if positive.any():
                    inset = rule["inset"]
                    interior |= positive & (inset_scores(color, polys, rule["weights"], inset["scale"]) >= inset["min_score"])
            dual = original | (site_rule_scores(color, polys, both) >= both["thr"])
            for tag, mask in (("base", original), ("inset", interior), ("two_models", dual)):
                predictions[tag][key] = [dict(obj, label="hotspot") for obj, keep in zip(objs, mask) if keep]
        total_truth.update(truth)
        for tag, pred in predictions.items():
            pooled[tag].update(pred)
            print(fold, tag, evaluate(truth, pred)["per_class"]["hotspot"], flush=True)
    for tag, pred in pooled.items():
        print("pooled", tag, evaluate(total_truth, pred)["per_class"]["hotspot"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stride", type=int, default=4)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive")
    main(args.stride)
