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


def collect(root, indices, modality, seg_params, limit=None, use_neighbours=False,
            cross=None):
    """蒐集逐模組樣本。`cross` 是 {index: 另一個模態的異常片數}。"""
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
        X, keep = image_features(gray, quads, use_neighbours=use_neighbours,
                                 cross=None if cross is None else cross.get(i, 0))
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


def fit_two_pass(root, indices, seg, clf_cls, use_neighbours=False, **kw):
    """兩階段訓練，讓 IR 分類器吃得到「配對的 EO 圖有幾片裂的」。

    1. 只用 EO 自己的特徵訓 EO 分類器，並在訓練折上挑它的機率門檻
    2. 用**那個模型**對每一張訓練影像的 EO 側做預測，得到 `n_crack`
    3. 把 `n_crack` 當影像層級特徵加進 IR 的特徵矩陣，訓 IR 分類器

    ⚠️ 第 2 步一定要用**模型的預測**而不是 GT。
       用 GT 訓練、用預測推論，特徵的分布在訓練與測試之間不一致，
       量出來的增益在測試集上不存在。這是本專案刻意多付一趟推論成本的原因。
    """
    clf = clf_cls(**kw)
    th = {}

    X_eo, y_eo = collect(root, indices, "EO", seg["EO"], use_neighbours=use_neighbours)
    clf.fit(X_eo, y_eo, "EO")
    th["EO"], _ = fit_threshold_for_f1(clf, X_eo, y_eo, "EO")

    n_crack = predict_eo_cracks(root, indices, seg["EO"], clf, th["EO"], use_neighbours)
    X_ir, y_ir = collect(root, indices, "IR", seg["IR"],
                         use_neighbours=use_neighbours, cross=n_crack)
    clf.fit(X_ir, y_ir, "IR")
    th["IR"], _ = fit_threshold_for_f1(clf, X_ir, y_ir, "IR")
    return clf, th


def predict_eo_cracks(root, indices, seg_eo, clf, threshold, use_neighbours=False):
    """{index: 該張 EO 影像被模型判成 crack 的片數}。"""
    out = {}
    for i in sorted(indices):
        p = image_path(root, i, "EO")
        quads = segment_with(seg_eo, p)
        if not quads:
            out[i] = 0
            continue
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        X, keep = image_features(gray, quads, use_neighbours=use_neighbours)
        if len(keep) == 0:
            out[i] = 0
            continue
        out[i] = int((clf.predict_proba(X, "EO") >= threshold).sum())
    return out
