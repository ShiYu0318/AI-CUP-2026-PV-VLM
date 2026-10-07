"""把測試集的假色 IR 反查成灰階，輸出一份正規化後的測試資料夾。

    .venv-repro/bin/python scripts/normalize_ir.py                 # data/test_set → data/test_set_norm
    .venv-repro/bin/python scripts/predict.py --test-dir data/test_set_norm ...

為什麼（RESULTS.md §15.10）：訓練集 IR 全是灰階，測試集 IR 有 28.7% 是假色色盤。
EO 與灰階 IR 原樣保留（硬連結，不佔空間）；彩色 IR 逐張選色盤反查成灰階。
同時輸出 `normalize_manifest.json`：哪些影像被轉換、用了哪個色盤、重建誤差多少。
"""
from __future__ import annotations

# ⚠️ 必須早於 numpy / cv2（RESULTS.md §14.26）
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse
import glob
import json
import os
from collections import Counter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join("data", "test_set"))
    ap.add_argument("--dst", default=os.path.join("data", "test_set_norm"))
    args = ap.parse_args()

    import cv2

    from pvvlm.palette import COLOR_THRESHOLD, colorfulness, to_gray

    manifest, used = {}, Counter()
    for m in ("EO", "IR"):
        os.makedirs(os.path.join(args.dst, m, "image"), exist_ok=True)
        for p in sorted(glob.glob(os.path.join(args.src, m, "image", "*.jpg"))):
            dst = os.path.join(args.dst, m, "image", os.path.basename(p))
            if os.path.exists(dst):
                os.remove(dst)
            im = cv2.imread(p)
            c = colorfulness(im) if m == "IR" else 0.0
            if m == "IR" and c > COLOR_THRESHOLD:
                gray, name, err = to_gray(im)
                # ⚠️ 存成無損 PNG 會改副檔名、讓 key 對不上；存 JPEG 品質 100，
                #    重新壓縮的誤差遠小於反查本身的誤差（往返測試 p95 = 5）
                cv2.imwrite(dst, gray, [cv2.IMWRITE_JPEG_QUALITY, 100])
                manifest[os.path.basename(p)] = {"palette": name, "err": round(err, 2),
                                                 "colorfulness": round(c, 2)}
                used[name] += 1
            else:
                os.link(p, dst)
    with open(os.path.join(args.dst, "normalize_manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"converted": manifest, "palettes": dict(used)}, f, ensure_ascii=False, indent=1)
    print(f"已輸出 {args.dst}：IR 轉換 {len(manifest)} 張（{dict(used)}），其餘原樣")


if __name__ == "__main__":
    main()
