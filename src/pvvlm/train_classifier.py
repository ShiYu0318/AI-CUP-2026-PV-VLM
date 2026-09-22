"""訓練逐模組異常分類器：蒐集樣本 → 擬合 → 挑機率門檻。

⚠️ 整個流程只吃 `indices`（呼叫端傳訓練折）。切分參數、分類器權重、
   機率門檻三者**都是學出來的**，任何一項用到驗證折就是洩漏。
"""
from __future__ import annotations

import cv2
import numpy as np

from .classify import ModuleClassifier, image_features, label_quads
from .dataset import MODALITY_ANOMALY, image_path, load_split
from .detect_classic import segment_with


def collect(root, indices, modality, seg_params, limit=None, use_neighbours=False):
    idx = sorted(indices)[: limit or len(indices)]
    S = load_split(root, idx, modality=modality)
    an = MODALITY_ANOMALY[modality]
    Xs, ys = [], []
    for i in idx:
        p = image_path(root, i, modality)
        quads = segment_with(seg_params, p)
        if not quads:
            continue
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        X, keep = image_features(gray, quads, use_neighbours=use_neighbours)
        if len(keep) == 0:
            continue
        y = label_quads([quads[k] for k in keep], S[(i, modality)].shapes, an)
        Xs.append(X)
        ys.append(y)
    if not Xs:
        return np.zeros((0, 0), np.float32), np.zeros(0, np.int64)
    return np.vstack(Xs), np.concatenate(ys)


def fit_threshold_for_f1(clf, X, y, modality, grid=np.arange(0.10, 0.95, 0.05)):
    """在訓練折上挑讓**該異常類別的 F1** 最大的機率門檻。

    ⚠️ 不是挑 accuracy，也不是固定 0.5。正樣本只佔 1.41%，
       0.5 這個預設門檻在 class_weight='balanced' 之下會過度樂觀，
       送出一大堆假陽性——而每個假陽性都直接扣 precision。
    """
    if len(y) == 0 or len(np.unique(y)) < 2:
        return 0.5, 0.0
    p = clf.predict_proba(X, modality)
    best, bs = 0.5, -1.0
    for t in grid:
        pred = p >= t
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        f = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        if f > bs:
            best, bs = float(t), f
    return best, bs
