"""DINOv2 分類器的快速改進實驗（標註框、場景分組 CV、特徵已快取）。

    .venv-repro/bin/python scripts/dinoexp.py

試的東西：
  - 正則化強度 C
  - **同圖對照**：熱點是「比同一張圖裡其他模組熱」，DINOv2 只看單一模組；
    加上「這個模組的特徵 − 同圖所有模組的平均特徵」，讓分類器看得到相對差異
  - 特徵 L2 正規化
"""
from __future__ import annotations

# ⚠️ 必須早於 numpy / torch / cv2（RESULTS.md §14.26）
import pvvlm.repro  # noqa: F401  # isort: skip

import sys

import numpy as np

sys.path.insert(0, "scripts")
from clsgen import ANOMALY, dino_features, gather, metrics  # noqa: E402


def context(F, owner):
    """每個框減去同一張影像所有框的平均特徵。"""
    out = np.empty_like(F)
    for i in np.unique(owner):
        m = owner == i
        out[m] = F[m] - F[m].mean(0, keepdims=True)
    return out


def main():
    pvvlm.repro.pin_runtime()
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from pvvlm.dataset import list_indices
    from pvvlm.scene import cv_splits

    root = "data/train_set"
    idx = list_indices(root)
    splits = cv_splits(root, idx, k=4)
    for m in ("IR", "EO"):
        rows = gather(root, idx, m)
        y = np.array([r[2] for r in rows]); owner = np.array([r[0] for r in rows])
        F = dino_features(root, rows, m)
        Fn = F / np.linalg.norm(F, axis=1, keepdims=True)
        feats = {
            "原始": F,
            "L2 正規化": Fn,
            "原始＋同圖對照": np.hstack([F, context(F, owner)]),
            "L2＋同圖對照": np.hstack([Fn, context(Fn, owner)]),
        }
        print(f"\n=== {m}（{ANOMALY[m]}，{y.sum()} 個）場景分組 CV ===", flush=True)
        for name, X in feats.items():
            for C in (0.05, 0.2, 0.5, 2.0):
                p = np.zeros(len(y))
                for tr, va in splits:
                    trm, vam = np.isin(owner, tr), np.isin(owner, va)
                    sc = StandardScaler().fit(X[trm])
                    lr = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
                    lr.fit(sc.transform(X[trm]), y[trm])
                    p[vam] = lr.predict_proba(sc.transform(X[vam]))[:, 1]
                auc, ap, f = metrics(y, p)
                print(f"  {name:14s} C={C:<5} AUC {auc:.4f}  AP {ap:.4f}  最佳 F1 {f:.4f}", flush=True)


if __name__ == "__main__":
    main()
