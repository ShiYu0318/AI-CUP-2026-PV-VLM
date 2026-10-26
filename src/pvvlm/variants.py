"""管線變體登錄表：`scripts/predict.py --variant <名稱>`。

builder 收 `(root, train_indices)`，回傳一個 `Pipeline`。
⚠️ **builder 只能看到 `train_indices`**：任何在驗證折上擬合的東西（門檻、模型權重）都是洩漏。

古典變體（門檻切分、格數計數、四角精修、GBDT／crop CNN）已移除（git tag `classic-archive`）。
"""
from __future__ import annotations

from .pipeline import Pipeline


def _yolo_dinoctx_L3(root, train_indices, seed=0):
    """**YOLO26-seg** 切模組 ＋ DINOv2-small＋同圖對照判異常（RESULTS.md §15.16）。

    S043 的熱點來源之一（`repro/recipes/s043.json` 的 dino 來源）。
    標註框、場景分組 CV（`scripts/dinoexp.py`，已移除）：同圖對照讓熱點 AUC 0.912 → 0.977——
    熱點的定義就是「比同一張圖裡其他模組熱」。

    ⚠️ YOLO 預測由 `PVVLM_YOLO_PRED` 指定（訓練影像＋測試影像，`:` 串接）。
    """
    from .dino import DinoClassifier, DinoEmbedder, classify_by_dino, collect_dino, oof_threshold
    from .yolo_seg import segment_from_yolo

    seg_fn = segment_from_yolo()
    emb = DinoEmbedder()
    clf = DinoClassifier()
    th = {}
    for m in ("EO", "IR"):
        F, y, owner = collect_dino(root, train_indices, m, seg_fn, emb, context=True)
        th[m], _ = oof_threshold(root, train_indices, F, y, owner, m, seed=seed)
        clf.fit(F, y, m)
    return Pipeline(segment=seg_fn, classify=classify_by_dino(emb, clf, th, context=True))


VARIANTS = {
    "yolo_dinoctx_L3": _yolo_dinoctx_L3,
}
