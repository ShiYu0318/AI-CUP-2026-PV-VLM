"""跨模態的**位置**對應：把 EO 的裂痕位置映射到 IR 的座標。

為什麼是這個（RESULTS.md §13.1）
--------------------------------
佇列的結論是「分類器需要的是**新資訊**，不是新容量」——
容量、集成、特徵工程都已經到頂（§8.6、§12.1）。

最大的未開發訊號是**跨模態的空間對應**。目前的跨模態特徵只有影像層級的
`x_any` / `x_count`（「這張 EO 有沒有裂、有幾片」），但已知：

    IR hotspot 的「板體破裂」語意群  177/178 在同 index 的 EO 有 crack（P=0.994）

如果連**位置**都能對上，那就不只是「這張圖有裂」，而是
「**這一片模組**在另一個感測器上是裂的」——強得多的訊號。

怎麼對應
--------
EO 與 IR **不是像素級配準**（解析度、FOV、裁切都不同，docs/01 §3.6），
所以不能直接用座標。但兩者拍的是**同一座陣列**，所以用
「模組在前景包圍盒內的相對位置」做對應是合理的近似。

⚠️ 這是**近似**，不是配準。它假設兩個感測器看到的是陣列的同一個子集。
   實測 panel 數完全相同的只有 239/1046，所以這個假設常常不成立——
   因此特徵設計成「到最近的 EO 裂痕的正規化距離」而不是硬性配對，
   讓模型自己學它該相信多少。
"""
from __future__ import annotations

import numpy as np

from .geometry import bbox, centroid


def foreground_bbox(quads):
    """一組框的整體包圍盒，當作正規化的參考框。"""
    if not quads:
        return None
    xs0, ys0, xs1, ys1 = zip(*(bbox(q) for q in quads))
    return min(xs0), min(ys0), max(xs1), max(ys1)


def normalised_centroids(quads, ref=None):
    """把每個框的質心正規化到參考框內的 [0,1]²。"""
    ref = ref or foreground_bbox(quads)
    if ref is None:
        return np.zeros((0, 2), np.float32)
    x0, y0, x1, y1 = ref
    w = max(x1 - x0, 1.0)
    h = max(y1 - y0, 1.0)
    out = []
    for q in quads:
        cx, cy = centroid(q)
        out.append([(cx - x0) / w, (cy - y0) / h])
    return np.asarray(out, np.float32)


def crack_locator(eo_quads, eo_labels, anomaly="crack"):
    """回傳一個函式：給 IR 模組的正規化質心，算「到最近 EO 裂痕的距離」。

    沒有任何 EO 裂痕時回傳 None——呼叫端據此填入「很遠」的預設值，
    而不是 0（0 會被模型讀成「就在裂痕上」）。
    """
    pts = [q for q, l in zip(eo_quads, eo_labels) if l == anomaly]
    if not pts:
        return None
    ref = foreground_bbox(eo_quads)
    nc = normalised_centroids(pts, ref)

    def _dist(ir_norm):
        if len(nc) == 0 or len(ir_norm) == 0:
            return np.full(len(ir_norm), 1.5, np.float32)
        d = np.sqrt(((ir_norm[:, None, :] - nc[None, :, :]) ** 2).sum(-1))
        return d.min(axis=1).astype(np.float32)

    return _dist


#: 沒有 EO 裂痕時填的距離。⚠️ 要比任何真實距離都大（正規化座標下對角線是 √2），
#: 而且**不能用 0**——0 的語意是「就在裂痕上」，剛好相反。
NO_CRACK_DIST = 1.5

CROSSLOC_FEATURES = ("xl_dist", "xl_near")


def crossloc_features(ir_quads, locator, near=0.12):
    """每個 IR 模組的 (到最近 EO 裂痕的正規化距離, 是否在 `near` 之內)。"""
    if not ir_quads:
        return np.zeros((0, 2), np.float32)
    nc = normalised_centroids(ir_quads)
    if locator is None:
        d = np.full(len(ir_quads), NO_CRACK_DIST, np.float32)
    else:
        d = locator(nc)
    return np.stack([d, (d <= near).astype(np.float32)], axis=1)
