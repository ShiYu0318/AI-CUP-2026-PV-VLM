"""「切在哪」的誤差是**模型表達不了**還是**位置偏了**？

    .venv/bin/python scripts/gridmodel.py

背景（RESULTS.md §14.10）
-------------------------
格數已經 98.5% 正確，剩下的切分空間（+0.0947）全部在格線的**位置**。

⚠️ 但「在灰階上找縫再吸附」這條路**已經死了**（§2.5）：
   黏連連通區的欄剖面是**平的**（EO 215~227、IR 186~203），模組之間沒有暗縫，
   剖面的谷底是面板**內部的電池格線**，照它切會切出 3.5 倍的框。
   → 沒有縫可以吸附，所以位置只能靠**幾何假設**，不能靠影像訊號。

那就要先知道現在的幾何假設（把包圍盒等分成 nx×ny）錯在哪：

    A. len(GT) != nx*ny  → **矩形格模型表達不了**（參差的陣列）
                            再怎麼調位置都不可能對，要換表示法
    B. len(GT) == nx*ny  → 模型對，錯的是位置
                            量等分格與 GT 的 IoU，看等距假設有多不成立
"""
from __future__ import annotations

# ⚠️ **必須早於 numpy / torch / cv2 的 import**：固定執行緒數，
#    否則同一份輸入在不同機器負載下會給出不同的數字（RESULTS.md §14.26）。
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse

import numpy as np

from pvvlm.dataset import image_path, kfold_splits, list_indices, load_split
from pvvlm.detect_classic import foreground_mask, split_uniform
from pvvlm.geometry import centroid, iou
from pvvlm.gridcount import component_crops, dominant_angle, grid_targets
from pvvlm.variants import _fit_segmenter_choice  # noqa: PLC2701


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/train_set")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--min-angle", type=float, default=6.0)
    args = ap.parse_args()

    import cv2

    idx = list_indices(args.root)
    tr, va = kfold_splits(idx, k=args.folds)[0]
    seg = _fit_segmenter_choice(args.root, set(tr))
    S = load_split(args.root, va)
    print(f"折 0 驗證 {len(va)} 張", flush=True)

    for m in ("EO", "IR"):
        th = seg[m].get("threshold", 12)
        n_comp = n_ragged = 0
        ragged_gt = exact_gt = 0
        ious, best_per_gt = [], []
        for i in va:
            p = image_path(args.root, i, m)
            gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            mask = foreground_mask(gray, th, seg[m].get("open_ksize", 3))
            _, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            comps = component_crops(gray, lab, stats, 100)
            if not comps:
                continue
            by_comp = {c[2][4]: [] for c in comps}
            for sh in S[(i, m)].shapes:
                cx, cy = centroid(sh.points)
                xi, yi = int(round(cx)), int(round(cy))
                if 0 <= yi < lab.shape[0] and 0 <= xi < lab.shape[1]:
                    k = int(lab[yi, xi])
                    if k in by_comp:
                        by_comp[k].append(sh.points)
            for _patch, _scal, box in comps:
                x, y, w, h, k = box
                qs = by_comp.get(k, [])
                if not qs:
                    continue
                ang = dominant_angle(qs)
                dev = min(ang, 90.0 - ang)
                t = grid_targets(qs, box, ang if dev >= args.min_angle else 0.0)
                if t is None:
                    continue
                n_comp += 1
                nx, ny = int(t[0]), int(t[1])
                if nx * ny != len(qs):
                    n_ragged += 1
                    ragged_gt += len(qs)
                    continue
                exact_gt += len(qs)
                sm = (lab[y : y + h, x : x + w] == k).astype(np.uint8)
                cells = split_uniform(sm, x, y, nx, ny, 0.25)
                if not cells:
                    continue
                for g in qs:
                    b = max((iou(g, c) for c in cells), default=0.0)
                    best_per_gt.append(b)
                ious.append(np.mean([max((iou(g, c) for c in cells), default=0.0)
                                     for g in qs]))

        b = np.asarray(best_per_gt)
        print(f"\n{m}：有 GT 的連通區 n={n_comp}")
        print(f"  A. 矩形格表達不了（len(GT) != nx*ny）：{n_ragged} 個"
              f"（{n_ragged/max(n_comp,1):.1%}），涵蓋 {ragged_gt} 個 GT 框")
        print(f"  B. 矩形格表達得了：{n_comp-n_ragged} 個，涵蓋 {exact_gt} 個 GT 框")
        if len(b):
            print(f"\n  B 那一群裡，每個 GT 框與最佳等分格的 IoU：")
            print(f"    中位 {np.median(b):.4f}   平均 {b.mean():.4f}")
            for t_ in (0.5, 0.75, 0.9):
                print(f"    IoU >= {t_}: {(b>=t_).mean():.1%}")
    print("\n讀法：A 佔比高 → 換表示法（逐列獨立的格數、或非矩形的切法）。"
          "\n      A 低但 B 的 IoU 也不高 → 等距假設不成立，要找不依賴影像訊號的幾何修正。"
          "\n      A 低且 B 的 IoU 很高 → 切分本身沒問題，損失在前景遮罩/連通區那一段。")


if __name__ == "__main__":
    main()
