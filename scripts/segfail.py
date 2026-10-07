"""現行切分還有 11% 的 GT 配不上——查它們長什麼樣。

    .venv/bin/python scripts/segfail.py

切分上界（把所有類別當成一類、只量框對不對）是 **0.8876**，
而 `solar_panel` 的分類已經飽和（oracle 只多 +0.0004，RESULTS.md §10.1）。
所以它剩下的損失**全部**是切分的，而這支要回答的是「是哪一種切分錯」。
"""
from __future__ import annotations

# ⚠️ **必須早於 numpy / torch / cv2 的 import**：固定執行緒數，
#    否則同一份輸入在不同機器負載下會給出不同的數字（RESULTS.md §14.26）。
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse

import cv2
import numpy as np

from pvvlm.dataset import image_path, kfold_splits, list_indices, load_split
from pvvlm.geometry import area, iou
from pvvlm.gridcount import detect_panels_counted
from pvvlm.refine import EnsembleRefiner
from pvvlm.variants import _fit_counter, _fit_refiner, _fit_segmenter_choice  # noqa: PLC2701


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/train_set")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--ens", type=int, default=3)
    args = ap.parse_args()

    idx = list_indices(args.root)
    tr, va = kfold_splits(idx, k=args.folds)[0]
    seg = _fit_segmenter_choice(args.root, set(tr))
    counter = _fit_counter(args.root, set(tr), seg)
    ref = EnsembleRefiner(
        [_fit_refiner(args.root, set(tr), seg, seed=k) for k in range(args.ens)]
    )
    S = load_split(args.root, va)

    for mod in ("EO", "IR"):
        best, sizes, per_img = [], [], []
        n_det = n_gt = 0
        for i in va:
            p = image_path(args.root, i, mod)
            q = detect_panels_counted(p, counter, mod,
                                      threshold=seg[mod].get("threshold", 12))
            if q:
                gray = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
                q = ref.refine(gray, q, mod, cv2)
            gts = [x.points for x in S[(i, mod)].shapes]
            n_det += len(q)
            n_gt += len(gts)
            miss = 0
            for gt in gts:
                b = max((iou(d, gt) for d in q), default=0.0)
                best.append(b)
                sizes.append(area(gt))
                miss += b <= 0.5
            if gts:
                per_img.append((miss / len(gts), len(gts), len(q), i))
        best = np.asarray(best)
        sizes = np.asarray(sizes)
        print(f"--- {mod}: n_det={n_det} / n_gt={n_gt}（比值 {n_det / max(n_gt,1):.3f}）")
        for lo, hi, name in ((0, 1e-9, "完全沒框到"), (1e-9, 0.25, "IoU 0~0.25"),
                             (0.25, 0.5, "IoU 0.25~0.5"), (0.5, 0.75, "IoU 0.5~0.75"),
                             (0.75, 1.01, "IoU 0.75~1")):
            m = (best >= lo) & (best < hi)
            if not m.any():
                continue
            print(f"   {name:14s} {m.mean():6.1%}   中位面積 {np.median(sizes[m]):8.0f}")
        bad = best <= 0.5
        print(f"   配不上的框面積分位 p25/med/p75: "
              f"{np.percentile(sizes[bad],25):.0f} / {np.median(sizes[bad]):.0f} / "
              f"{np.percentile(sizes[bad],75):.0f}")
        print(f"   全部框     面積分位 p25/med/p75: "
              f"{np.percentile(sizes,25):.0f} / {np.median(sizes):.0f} / "
              f"{np.percentile(sizes,75):.0f}")
        per_img.sort(reverse=True)
        worst = [f"{i}(漏{r:.0%},GT{g},det{d})" for r, g, d, i in per_img[:6]]
        print(f"   最差的影像：{', '.join(worst)}")
        conc = sum(r for r, _, _, _ in per_img[: max(1, len(per_img) // 10)])
        print(f"   ⚠️ 最差 10% 的影像貢獻了 "
              f"{conc / max(sum(r for r, _, _, _ in per_img), 1e-9):.0%} 的漏配")


if __name__ == "__main__":
    main()
