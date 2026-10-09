"""YOLO 信心門檻掃描：fold0 驗證影像上，類別無關的 TIoU F（協定 A）。

    PVVLM_YOLO_PRED=cache/yolo_pred/f0ep1_train.json .venv-repro/bin/python scripts/yolo_sweep.py
"""
# ⚠️ 必須早於 numpy / torch / cv2（RESULTS.md §14.26）
import pvvlm.repro  # noqa: F401  # isort: skip

import os
import sys

from pvvlm.dataset import image_path, list_indices, load_split
from pvvlm.scene import cv_splits
from pvvlm.scoring import PROTOCOL_FAMILY, Prediction, evaluate
from pvvlm.yolo_seg import _load


def main(fold=0):
    root = "data/train_set"
    idx = list_indices(root)
    _, va = cv_splits(root, idx, k=4)[fold]
    preds = _load()
    gt = {}
    S = {m: load_split(root, va, modality=m) for m in ("EO", "IR")}
    for m in ("EO", "IR"):
        for i in va:
            gt[(i, m)] = [Prediction("solar_panel", s.points) for s in S[m][(i, m)].shapes]
    print(f"fold{fold} 驗證：{len(va)} 個 index、{sum(len(v) for v in gt.values())} 個模組")
    for conf in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        row = []
        for m in ("EO", "IR", None):
            ks = [k for k in gt if m is None or k[1] == m]
            pr = {k: [Prediction("solar_panel", d["q"]) for d in preds[os.path.abspath(str(image_path(root, k[0], k[1])))]
                      if d["c"] >= conf] for k in ks}
            r = evaluate({k: gt[k] for k in ks}, pr, PROTOCOL_FAMILY[0], classes=("solar_panel",))
            c = r["per_class"]["solar_panel"]
            R, P = c["recall"], c["precision"]
            row.append(f"{(m or '全部'):>4s} R {R:.3f} P {P:.3f} F {2*P*R/(P+R) if P+R else 0:.4f}")
        print(f"conf {conf:.1f}  " + "   ".join(row), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
