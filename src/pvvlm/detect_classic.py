"""零訓練的古典 CV 定位器。

為什麼從這裡開始
----------------
實測（docs/01 §3.5）：**標註多邊形之外的前景像素比率是 0.000**——
兩個模態、40 張抽樣都一樣。非黑像素完全等於被標註模組的聯集。
也就是說影像已經被前處理成「只留模組、其餘塗黑」。

所以定位的下界不是某個深度模型，而是「門檻 → 連通區 → 切成單片模組」。
這支就是那個下界。任何深度模型都必須先打敗它才值得付訓練成本。
"""
from __future__ import annotations

import cv2
import numpy as np

DEFAULT_THRESHOLD = 12


def foreground_mask(gray, threshold=DEFAULT_THRESHOLD, open_ksize=3):
    m = (gray > threshold).astype(np.uint8)
    if open_ksize:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (open_ksize, open_ksize))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    return m


def quad_from_contour(cnt, epsilon_frac=0.02):
    """把輪廓化成 4 點四邊形。先試多邊形逼近，退回最小外接旋轉矩形。

    優先四邊形而不是 minAreaRect 的理由：實測 99.2% 的 GT 是四邊形，
    而且面板有透視變形（不是正矩形），minAreaRect 會比 GT 大一圈，
    在 TIoU 的 Ot 項上會吃到「吞掉隔壁模組」的懲罰。
    """
    peri = cv2.arcLength(cnt, True)
    ap = cv2.approxPolyDP(cnt, epsilon_frac * peri, True)
    if len(ap) == 4:
        return [(float(p[0][0]), float(p[0][1])) for p in ap]
    rect = cv2.minAreaRect(cnt)
    return [(float(x), float(y)) for x, y in cv2.boxPoints(rect)]


def components_to_quads(mask, min_area=100):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        if cv2.contourArea(c) < min_area:
            continue
        out.append(quad_from_contour(c))
    return out


def detect_panels(image_path, threshold=DEFAULT_THRESHOLD, min_area=100, open_ksize=3):
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(image_path)
    return components_to_quads(foreground_mask(gray, threshold, open_ksize), min_area)


#: 門檻掃描的候選值。實測（docs/RESULTS.md §2.4）最佳值**分模態不同**：
#: EO 的面板是深藍色、貼近黑背景，門檻要低；
#: IR 的面板是亮灰色、模組間的接縫是「暗但不全黑」，門檻要高才切得開。
THRESHOLD_GRID = (8, 12, 20, 30, 45, 60, 80, 100, 120, 140)


def fit_threshold(root, indices, modality, grid=THRESHOLD_GRID, sample=60, seed=42):
    """在**訓練折**上挑每個模態的前景門檻。

    ⚠️ 這是有學習的一步，所以只能吃訓練折的 index。
       在全資料集上挑門檻再拿同一份資料評估就是洩漏——
       `variants.py` 的 builder 簽章只拿得到 `train_indices`，靠簽章擋住。

    目標函數用的是**端到端會在意的東西的代理**：
    切出來的四邊形與 GT 的 TIoU-recall + TIoU-precision 的調和平均。
    不用「連通區數 == GT 數」當目標，因為數字對了不代表框對了。
    """
    import random

    from .dataset import image_path, load_split
    from .scoring import match_one_image

    idx = sorted(indices)
    rng = random.Random(seed)
    if len(idx) > sample:
        idx = rng.sample(idx, sample)
    S = load_split(root, idx, modality=modality)

    best, best_s = grid[0], -1.0
    for t in grid:
        r_sum = p_sum = 0.0
        n_gt = n_det = 0
        for i in idx:
            gts = [s.points for s in S[(i, modality)].shapes]
            dets = detect_panels(image_path(root, i, modality), threshold=t)
            _, rs, ps = match_one_image(gts, dets)
            r_sum += rs
            p_sum += ps
            n_gt += len(gts)
            n_det += len(dets)
        r = r_sum / n_gt if n_gt else 0.0
        p = p_sum / n_det if n_det else 0.0
        s = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        if s > best_s:
            best, best_s = t, s
    return best, best_s
