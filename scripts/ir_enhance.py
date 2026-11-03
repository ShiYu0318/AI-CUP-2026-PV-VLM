"""IR 影像推論前的對比增強（RESULTS.md §15.69）：低對比灰階 IR 的模組框會合併或漏框（§15.68）。

    .venv-repro/bin/python scripts/ir_enhance.py --src 'cache/ocv/of0/orig/IR_*.jpg' --dst cache/ocv/of0/orig_clahe --method clahe

- clahe：灰階 CLAHE（clipLimit 2、8×8 格）
- stretch：每張影像第 1～99 百分位線性拉伸到 0～255
輸出三通道灰階 JPEG（品質 95），檔名不變。
"""
import argparse
import glob
import os

import cv2
import numpy as np


def enhance(gray, method):
    if method == "clahe":
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    lo, hi = np.percentile(gray, [1, 99])
    return np.clip((gray.astype(np.float32) - lo) * 255.0 / max(hi - lo, 1.0), 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="影像 glob")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--method", choices=["clahe", "stretch"], required=True)
    a = ap.parse_args()
    os.makedirs(a.dst, exist_ok=True)
    files = sorted(glob.glob(a.src))
    for f in files:
        g = enhance(cv2.imread(f, cv2.IMREAD_GRAYSCALE), a.method)
        cv2.imwrite(os.path.join(a.dst, os.path.basename(f)), cv2.merge([g, g, g]), [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"{a.method}：{len(files)} 張 → {a.dst}")


if __name__ == "__main__":
    main()
