"""點狀熱點：模組內「小、圓、比周圍明顯亮」的亮點——不需要訓練（RESULTS.md §15.56）。

為什麼
------
- 訓練集的熱點是**整片模組**的框（面積 ≈ 同圖 panel 的 0.9～1.4 倍），判斷依據是模組內有局部亮點：
  以「p99 − 平均」排序，熱點是同圖第 1 名的比例 94.6%（平均亮度只有 3.6%）。
- 測試集的熱點幾乎全在假色 IR（只送灰階影像的熱點 S030 = .0138），而假色影像反查成灰階後最亮的 12% 飽和，
  白點與整片偏亮的模組一起被壓成 255——之前的亮斑分數（§15.47，在反查灰階上量）因此失效。
  這裡直接在**原始影像的亮度**（三通道平均）上量，白點（三通道都高）與淡黃亮區（藍色低）分得開。
- 定義：亮度（σ=1 平滑）的局部極大值，峰值 − 外圍環（半徑 5～9 像素）的第 75 百分位；
  只取模組內縮 12% 範圍內的點（避開模組邊緣旁的暗縫），模組分數 = 其中最大的對比。

訓練集（標註模組框、灰階影像轉三通道）：AUC .934、AP .599（亮斑分數 AP .295～.403）；
沒有熱點的 8 組在分數 ≥ 60 時幾乎沒有誤報。灰階與假色的對比幅度不同，門檻要在測試影像上依數量校準。
"""
from __future__ import annotations

import numpy as np


def dot_map(img_bgr, r1=5, r2=9, min_peak=180):
    """回傳 [(x, y, 對比)]：亮度局部極大值的峰值 − 外圍環第 75 百分位。"""
    import cv2

    L = cv2.GaussianBlur(img_bgr.astype(np.float32).mean(2), (0, 0), 1.0)
    mx = cv2.dilate(L, np.ones((2 * r1 + 1, 2 * r1 + 1), np.uint8))
    ys, xs = np.where((L == mx) & (L >= min_peak))
    yy, xx = np.mgrid[-r2:r2 + 1, -r2:r2 + 1]
    ring = (yy ** 2 + xx ** 2 >= r1 ** 2) & (yy ** 2 + xx ** 2 <= r2 ** 2)
    h, w = L.shape
    out = []
    for y, x in zip(ys, xs):
        if r2 <= y < h - r2 and r2 <= x < w - r2:
            patch = L[y - r2:y + r2 + 1, x - r2:x + r2 + 1]
            out.append((int(x), int(y), float(L[y, x] - np.percentile(patch[ring], 75))))
    return out


def module_scores(img_bgr, polys, shrink=0.12):
    """每片模組的點狀熱點分數（模組內縮 shrink 後範圍內最大的對比；沒有亮點為 0）。"""
    import cv2

    dots = dot_map(img_bgr)
    sc = np.zeros(len(polys), np.float32)
    for i, p in enumerate(polys):
        q = np.asarray(p, np.float32)
        c = q.mean(0)
        q = c + (q - c) * (1 - shrink)
        for x, y, v in dots:
            if v > sc[i] and cv2.pointPolygonTest(q, (float(x), float(y)), False) >= 0:
                sc[i] = v
    return sc


YY, XX = np.mgrid[-9:10, -9:10]
RING = (np.hypot(YY, XX) >= 4) & (np.hypot(YY, XX) <= 8)


def blob_scores(lum, polys, margin=5):
    from .modules import rectify_module
    import cv2

    if not len(polys):
        return np.empty(0)
    lum = lum.astype(np.float32, copy=False)
    S = np.stack([rectify_module(lum, p) for p in polys])
    Z = S - np.median(S.reshape(len(S), -1), 1)[:, None, None]
    T = np.median(Z, 0) if len(S) >= 4 else np.zeros_like(Z[0])
    scale = 1.4826 * np.median(np.abs(Z)) + 1.0
    out = []
    for z in Z:
        r = cv2.GaussianBlur(z - T, (0, 0), 1.0)
        inner = r[margin:-margin, margin:-margin]
        y, x = np.unravel_index(inner.argmax(), inner.shape)
        y, x = y + margin, x + margin
        win = np.pad(r, 9, mode="edge")[y:y + 19, x:x + 19]
        out.append(float((r[y, x] - np.median(win[RING])) / scale))
    return np.asarray(out)
