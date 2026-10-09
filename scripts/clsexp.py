"""YOLO 框上的分類器變體比較（場景分組折外 F1），重用 clslab 的特徵快取。

    PVVLM_YOLO_CONF=0.5 .venv-repro/bin/python scripts/clsexp.py --train-pred cache/yolo_pred/f0ep1_train.json
"""
# ⚠️ 必須早於 numpy / torch / cv2（RESULTS.md §14.26）
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, "scripts")
from clslab import boxes, ctx, features  # noqa: E402


def knn_ctx(F, owner, centers, k=8):
    """每個框減去**同圖最近 k 片**模組的平均特徵（不含自己）。"""
    out = np.empty_like(F)
    for i in np.unique(owner):
        m = np.where(owner == i)[0]
        if len(m) == 1:
            out[m] = 0
            continue
        c = centers[m]
        d = ((c[:, None] - c[None]) ** 2).sum(-1)
        np.fill_diagonal(d, np.inf)
        nn = np.argsort(d, 1)[:, : min(k, len(m) - 1)]
        out[m] = F[m] - F[m][nn].mean(1)
    return np.hstack([F, out])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-pred", required=True)
    a = ap.parse_args()
    pvvlm.repro.pin_runtime()
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from sklearn.preprocessing import StandardScaler

    from pvvlm.classify import label_quads
    from pvvlm.dataset import MODALITY_ANOMALY, image_path, list_indices, load_split
    from pvvlm.dino import DinoEmbedder, best_f1_threshold
    from pvvlm.scene import cv_splits

    conf = float(os.environ.get("PVVLM_YOLO_CONF", 0.5))
    root = "data/train_set"
    idx = list_indices(root)
    splits = cv_splits(root, idx, k=4)
    trb = boxes(a.train_pred, conf)
    tname = os.path.basename(a.train_pred).split(".")[0]
    for m in ("IR", "EO"):
        S = load_split(root, idx, modality=m)
        items, ys, cs = [], [], []
        for i in idx:
            p = os.path.abspath(str(image_path(root, i, m)))
            qs = trb[p]
            items.append((p, qs))
            if qs:
                ys.append(label_quads(qs, S[(i, m)].shapes, MODALITY_ANOMALY[m]))
                cs += [np.mean(q, 0) for q in qs]
        y = np.concatenate(ys); centers = np.array(cs)
        F, own = features(f"{tname}_{m}", items, DinoEmbedder())
        img_of = np.array(idx)[own]

        def oof(X, C):
            p = np.zeros(len(y))
            for tr, va in splits:
                trm, vam = np.isin(img_of, tr), np.isin(img_of, va)
                sc = StandardScaler().fit(X[trm])
                lr = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(sc.transform(X[trm]), y[trm])
                p[vam] = lr.predict_proba(sc.transform(X[vam]))[:, 1]
            return p

        print(f"\n=== {m}（{MODALITY_ANOMALY[m]}）{len(y)} 框、異常 {y.sum()} ===", flush=True)
        P = {}
        for name, X in (("原始", F), ("同圖對照", ctx(F, own)), ("鄰近8片", knn_ctx(F, own, centers, 8)),
                        ("鄰近4片", knn_ctx(F, own, centers, 4))):
            for C in (0.1, 0.5):
                p = oof(X, C); P[(name, C)] = p
                print(f"  {name:6s} C={C:<4} AP {average_precision_score(y, p):.4f}  F1 {best_f1_threshold(p, y)[1]:.4f}", flush=True)
        for (n1, n2) in (("原始", "同圖對照"), ("原始", "鄰近8片"), ("同圖對照", "鄰近8片")):
            p = (P[(n1, 0.5)] + P[(n2, 0.5)]) / 2
            print(f"  平均({n1}+{n2})  AP {average_precision_score(y, p):.4f}  F1 {best_f1_threshold(p, y)[1]:.4f}", flush=True)


if __name__ == "__main__":
    main()
