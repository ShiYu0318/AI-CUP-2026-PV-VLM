"""把假色熱影像（色盤）反查回灰階——讓測試集的彩色 IR 與訓練集的灰階 IR 同一種表示。

為什麼（RESULTS.md §15.10）
---------------------------
訓練集的 IR **全部是灰階**（色彩度 0%），測試集的 IR 有 **28.7%（200 張）是假色色盤**
（紫→橘→黃）。管線以 `cv2.IMREAD_GRAYSCALE` 讀影像，色盤被轉成亮度，
「越亮越熱」的對應與對比都與訓練集不同。

做法
----
逐張選色盤（inferno／hot／gnuplot2，以重建誤差最小者為準；實測 200 張中
161 / 30 / 9 張），每個像素找色盤上最近的顏色，取它在色盤上的位置當灰階值：
0＝畫面最冷、255＝最熱——等同訓練集那種「越熱越白」的灰階。

⚠️ 色盤查表存在 `thermal_palettes.npz`（由 matplotlib 匯出），
   執行時不需要 matplotlib，結果完全可重現。
⚠️ 這是**資料層的正規化**，不碰任何模型：`scripts/normalize_ir.py` 輸出一份
   正規化後的測試資料夾，`predict.py --test-dir` 指過去即可。
"""
from __future__ import annotations

import os

import numpy as np

_LUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "thermal_palettes.npz")
COLOR_THRESHOLD = 10.0      # 色彩度高於這個值才當作假色色盤（訓練 IR 全是 0）
_QBITS = 6                  # RGB 量化成 64³ 的立方體做快速反查


def palettes():
    z = np.load(_LUT_PATH)
    return {k: z[k].astype(np.float32) for k in z.files}


def colorfulness(bgr):
    """前景像素的平均通道差。灰階影像 ≈ 0。"""
    im = bgr.astype(np.float32)
    fg = im.max(2) > 12
    if fg.sum() < 100:
        return 0.0
    b, g, r = (im[..., i][fg] for i in range(3))
    return float(np.mean(np.abs(r - g) + np.abs(g - b) + np.abs(r - b)) / 3)


_CUBE = {}


def _inverse_cube(name, lut):
    """64³ 的 RGB 立方體 → 色盤索引（最近鄰）。每個色盤只算一次。"""
    if name not in _CUBE:
        q = (np.arange(1 << _QBITS) + 0.5) * (256 >> _QBITS)
        R, G, B = np.meshgrid(q, q, q, indexing="ij")
        pts = np.stack([R, G, B], -1).reshape(-1, 3).astype(np.float32)
        idx = np.empty(len(pts), np.uint8)
        for s in range(0, len(pts), 65536):
            d = ((pts[s:s + 65536, None, :] - lut[None]) ** 2).sum(-1)
            idx[s:s + 65536] = d.argmin(1)
        _CUBE[name] = idx.reshape((1 << _QBITS,) * 3)
    return _CUBE[name]


def best_palette(rgb, sample=3000, seed=0):
    """(色盤名稱, 中位重建誤差)：用前景像素的最近鄰距離挑色盤。"""
    px = rgb.reshape(-1, 3).astype(np.float32)
    px = px[px.max(1) > 12]
    if len(px) > sample:
        px = px[np.random.default_rng(seed).choice(len(px), sample, replace=False)]
    errs = {}
    for name, lut in palettes().items():
        d = ((px[:, None, :] - lut[None]) ** 2).sum(-1).min(1) ** 0.5
        errs[name] = float(np.median(d))
    name = min(errs, key=errs.get)
    return name, errs[name]


def to_gray(bgr):
    """假色色盤影像 → 灰階（uint8）。回傳 (gray, 色盤名稱, 誤差)。

    背景（三通道都很暗）維持 0，與訓練集「框外塗黑」的前處理一致。
    """
    rgb = bgr[..., ::-1]
    name, err = best_palette(rgb)
    cube = _inverse_cube(name, palettes()[name])
    q = (rgb >> (8 - _QBITS)).astype(np.intp)
    gray = cube[q[..., 0], q[..., 1], q[..., 2]].astype(np.uint8)
    gray[bgr.max(2) <= 12] = 0
    return gray, name, err


#: 訓練集 IR 前景（> 12）的 p5 / p50 / p95（各張中位；RESULTS.md §15.44）
TRAIN_IR_PCT = (97.0, 164.0, 204.0)


def match_intensity(gray, ref=TRAIN_IR_PCT):
    """假色反查後的灰階 IR → 前景分位數對齊到訓練集（分段線性；背景維持 0）。

    為什麼（§15.44）：測試集的假色 IR 反查後前景 p5 / p50 / p95 = 105 / 203 / 255（訓練集 97 / 164 / 204），
    整體偏亮、分布拉寬、最亮的 5% 飽和——相機輸出假色時自動拉伸了溫度範圍。熱點正是最亮的部分，
    會和偏亮的正常模組一起被壓在 255。這裡只把可還原的部分（整體亮度與寬度）拉回訓練集的範圍。
    """
    import numpy as np

    g = gray.astype(np.float32)
    fg = g > 12
    if fg.sum() < 500:
        return gray
    p5, p50, p95 = np.percentile(g[fg], [5, 50, 95])
    if not (p5 < p50 < p95):
        return gray
    top = ref[2] + (255 - p95) * (ref[2] - ref[1]) / max(p95 - p50, 1e-6)
    out = np.interp(g, [0, p5, p50, p95, 255], [0, ref[0], ref[1], ref[2], min(255.0, top)])
    out[~fg] = 0
    return np.clip(out, 0, 255).astype(np.uint8)
