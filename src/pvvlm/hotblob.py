"""模組內的局部亮斑（點狀熱點）分數——不靠學習、依物理定義（RESULTS.md §15.47）。

熱點 = 模組內有一個**比周圍明顯更亮**的小斑點。測試集的熱點多是遠景模組上的圓形亮斑
（`cache/sheet_test_palette_hot.jpg`），而訓練集的遠景熱點幾乎只有 G02 那一個地點（190 張連拍）——
模型學不起來。這裡直接量：

- `blob`：模組內（內縮避開邊框）高斯平滑後的最高亮度 − 模組中位亮度
- `rel`：`blob` 相對同一張影像其他模組的離群程度 = (blob − 中位) ÷ (1.4826 × MAD)，
  熱點的標準是「比同圖其他模組突出」，不是「有亮點」
"""
from __future__ import annotations

import numpy as np


def module_blob(gray, poly, shrink=0.12, sigma_frac=0.03):
    import cv2

    q = np.asarray(poly, np.float32)
    x0, y0 = np.floor(q.min(0)).astype(int)
    x1, y1 = np.ceil(q.max(0)).astype(int)
    h, w = gray.shape
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return 0.0
    crop = gray[y0:y1, x0:x1].astype(np.float32)
    mask = np.zeros(crop.shape, np.uint8)
    cv2.fillPoly(mask, [np.round(q - [x0, y0]).astype(np.int32)], 1)
    side = np.sqrt(max(mask.sum(), 1))
    k = max(1, int(side * shrink))
    mask = cv2.erode(mask, np.ones((k, k), np.uint8))
    if mask.sum() < 9:
        return 0.0
    sm = cv2.GaussianBlur(crop, (0, 0), max(0.6, side * sigma_frac))
    vals = crop[mask > 0]
    return float(sm[mask > 0].max() - np.median(vals))


def image_scores(gray, polys):
    """回傳 (blob, rel) 兩個陣列，對應 polys 的順序。"""
    b = np.array([module_blob(gray, p) for p in polys], np.float32)
    if len(b) < 3:
        return b, np.zeros_like(b)
    med = np.median(b)
    mad = 1.4826 * np.median(np.abs(b - med)) + 1e-3
    return b, (b - med) / mad
