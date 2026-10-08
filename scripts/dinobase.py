"""DINOv2-base 對 small：IR 熱點在標註框、場景分組 CV 上的比較（含同圖對照）。

    .venv-repro/bin/python scripts/dinobase.py
"""
from __future__ import annotations

# ⚠️ 必須早於 numpy / torch / cv2（RESULTS.md §14.26）
import pvvlm.repro  # noqa: F401  # isort: skip

import hashlib
import os
import sys

import numpy as np

sys.path.insert(0, "scripts")
from clsgen import dino_features, gather, metrics  # noqa: E402
from dinoexp import context  # noqa: E402


def base_features(root, rows, m):
    """base 的特徵快取——⚠️ 檔名要含模型名，否則會讀到 small 的快取。"""
    import cv2

    from pvvlm.dataset import image_path
    from pvvlm.dino import DinoEmbedder, warp_crop

    key = hashlib.sha256(repr([(r[0], r[1]) for r in rows]).encode()).hexdigest()[:12]
    p = os.path.join("cache", f"dino-base_{m}_224_{key}.npy")
    if os.path.exists(p):
        return np.load(p)
    emb = DinoEmbedder(model_name="facebook/dinov2-base")
    feats, cur, last, im = [], [], None, None
    for i, quad, _ in rows:
        if i != last:
            im = cv2.imread(str(image_path(root, i, m)))[..., ::-1].copy(); last = i
        cur.append(warp_crop(im, quad))
        if len(cur) == 256:
            feats.append(emb.embed_crops(np.stack(cur))); cur = []
    if cur:
        feats.append(emb.embed_crops(np.stack(cur)))
    F = np.concatenate(feats); np.save(p, F)
    return F


def main():
    pvvlm.repro.pin_runtime()
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from pvvlm.dataset import list_indices
    from pvvlm.scene import cv_splits

    root = "data/train_set"
    idx = list_indices(root)
    splits = cv_splits(root, idx, k=4)
    m = "IR"
    rows = gather(root, idx, m)
    y = np.array([r[2] for r in rows]); owner = np.array([r[0] for r in rows])
    for name, F in (("small", dino_features(root, rows, m)), ("base", base_features(root, rows, m))):
        X = np.hstack([F, context(F, owner)])
        p = np.zeros(len(y))
        for tr, va in splits:
            trm, vam = np.isin(owner, tr), np.isin(owner, va)
            sc = StandardScaler().fit(X[trm])
            lr = LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced").fit(sc.transform(X[trm]), y[trm])
            p[vam] = lr.predict_proba(sc.transform(X[vam]))[:, 1]
        auc, ap, f = metrics(y, p)
        print(f"DINOv2-{name}＋同圖對照  AUC {auc:.4f}  AP {ap:.4f}  最佳 F1 {f:.4f}", flush=True)


if __name__ == "__main__":
    main()
