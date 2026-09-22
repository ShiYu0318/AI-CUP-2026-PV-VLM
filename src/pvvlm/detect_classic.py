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
