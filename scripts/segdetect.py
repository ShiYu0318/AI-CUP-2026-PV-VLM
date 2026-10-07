"""切壞的影像，推論時分辨得出來嗎？沒有 GT 的情況下量五個訊號的辨識力。

    .venv/bin/python scripts/segdetect.py

背景（RESULTS.md §11.1）
------------------------
最差 10% 的影像貢獻了 70%（EO）/ 87%（IR）的漏配。
如果能在**推論時**認出那一群，就能對它們做別的事
（退回跨模態錨點、換切分法、或至少不要硬切）。

⚠️ 但 fallback 的前提是**認得出來**。§11.2 的教訓是先量再建：
   五個訊號的 AUC 都接近 0.5 的話，`count_fallback` 這條路就不用走了——
   不是 fallback 做得不好，是**沒有東西可以觸發它**。

量的五個訊號（全部推論時可得，不用 GT）
--------------------------------------
1. `conf_min` / `conf_mean`  計數器 softmax 信心（兩軸取較小）
2. `tilt`                    格線偏離軸對齊的角度（古典梯度直方圖）
3. `aspect_dev`              切出來的格子長寬比偏離 MODULE_ASPECT 多少
4. `fill`                    格子總面積 ÷ 前景遮罩面積
5. `n_det`                   偵測片數本身
"""
from __future__ import annotations

# ⚠️ **必須早於 numpy / torch / cv2 的 import**：固定執行緒數，
#    否則同一份輸入在不同機器負載下會給出不同的數字（RESULTS.md §14.26）。
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse

import numpy as np

from pvvlm.dataset import image_path, kfold_splits, list_indices, load_split
from pvvlm.detect_classic import MODULE_ASPECT, foreground_mask
from pvvlm.geometry import area as poly_area
from pvvlm.geometry import bbox
from pvvlm.gridcount import component_crops, dominant_angle
from pvvlm.pipeline import memoise_segment, segment_counted
from pvvlm.refine import EnsembleRefiner
from pvvlm.scoring import match_one_image
from pvvlm.variants import _fit_counter, _fit_refiner, _fit_segmenter_choice  # noqa: PLC2701


def auc(score, y):
    """score 愈大愈可能是正類（＝切壞了）。"""
    s, yy = np.asarray(score, float), np.asarray(y, float)
    good = np.isfinite(s)
    s, yy = s[good], yy[good]
    if yy.sum() == 0 or yy.sum() == len(yy):
        return float("nan")
    o = np.argsort(-s)
    yy = yy[o]
    tp = np.cumsum(yy) / yy.sum()
    fp = np.cumsum(1 - yy) / (1 - yy).sum()
    return float(np.trapezoid(tp, fp))


def counter_conf(root, i, modality, counter, seg):
    import cv2

    p = image_path(root, i, modality)
    gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    mask = foreground_mask(gray, seg[modality].get("threshold", 12), 3)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    comps = component_crops(gray, lab, stats, 100)
    if not comps:
        return np.nan, np.nan
    X = np.stack([c[0] for c in comps])
    S = np.stack([c[1] for c in comps]).astype(np.float32)
    _, _, conf = counter.predict(X, S, modality, with_conf=True)
    return float(conf.min()), float(conf.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/train_set")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--worst", type=float, default=0.10)
    args = ap.parse_args()

    idx = list_indices(args.root)
    tr, va = kfold_splits(idx, k=args.folds)[0]
    seg = _fit_segmenter_choice(args.root, set(tr))
    counter = _fit_counter(args.root, set(tr), seg, seed=0)
    ref = EnsembleRefiner([_fit_refiner(args.root, set(tr), seg, seed=k) for k in range(3)])
    seg_fn = memoise_segment(segment_counted(seg, counter, ref))
    print(f"折 0 驗證 {len(va)} 張，切分器就緒", flush=True)

    import cv2

    S = load_split(args.root, va)
    for modality in ("EO", "IR"):
        rows = []
        for i in va:
            gts = [s.points for s in S[(i, modality)].shapes]
            if not gts:
                continue
            p = image_path(args.root, i, modality)
            quads = seg_fn(p, modality)
            if not quads:
                continue
            _, r, pr = match_one_image(gts, quads)
            R, P = r / len(gts), pr / len(quads)
            F = 2 * P * R / (P + R) if (P + R) else 0.0

            cmin, cmean = counter_conf(args.root, i, modality, counter, seg)
            angs = [dominant_angle([q]) for q in quads]
            med = float(np.median(angs)) if angs else 0.0
            tilt = min(med, 90 - med)
            asp = []
            for q in quads:
                x0, y0, x1, y1 = bbox(q)
                w, h = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
                asp.append(abs(np.log((max(w, h) / min(w, h)) / MODULE_ASPECT)))
            gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            fg = float(foreground_mask(gray, seg[modality].get("threshold", 12), 3).sum()) / 255.0
            qa = float(sum(poly_area(q) for q in quads))
            rows.append(dict(F=F, conf_min=cmin, conf_mean=cmean, tilt=tilt,
                             aspect_dev=float(np.median(asp)) if asp else np.nan,
                             fill=qa / fg if fg > 0 else np.nan, n_det=float(len(quads))))

        F = np.array([r["F"] for r in rows])
        k = max(int(len(F) * args.worst), 1)
        cut = np.sort(F)[k - 1]
        bad = (F <= cut).astype(float)
        print(f"\n{modality}：n={len(rows)} 張，最差 {args.worst:.0%}（n={int(bad.sum())}）"
              f"的 F ≤ {cut:.3f}；整體中位 F = {np.median(F):.3f}")
        print(f"  {'訊號':14s} {'AUC':>7s}   （0.5 = 認不出來）")
        for name, sign in (("conf_min", -1), ("conf_mean", -1), ("tilt", +1),
                           ("aspect_dev", +1), ("fill", +1), ("n_det", +1)):
            v = np.array([r[name] for r in rows], float)
            a = auc(sign * v, bad)
            # 兩個方向都看：事前不知道 fill 太大還是太小才是壞的
            a2 = auc(-sign * v, bad)
            best = a if (np.isnan(a2) or a >= a2) else a2
            d = "↑壞" if best == a else "↓壞"
            print(f"  {name:14s} {best:7.4f}   {d}")

    print("\n讀法：最高的 AUC 決定 `count_fallback` 值不值得做。"
          "\n      全部 ≈0.5 → 沒有觸發訊號，這條路是死的；"
          "\n      有一個 ≥0.75 → 可以用它挑出壞影像，再決定對它們做什麼。")


if __name__ == "__main__":
    main()
