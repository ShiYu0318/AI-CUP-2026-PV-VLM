"""給計數器**完美的 (nx, ny)**，切分能好多少？把「切幾片」與「切在哪」分開。

    .venv/bin/python scripts/countoracle.py

背景（RESULTS.md §14.10）
-------------------------
計數器在連通區層級已經 **98.5%** 正確（聯合 top-1，`counttopk.py`），
錯誤 100% 集中在最低 10% 信心那一群。
但切分的整族平均只有 ~0.84，上界 0.8859——**剩下的空間在哪一段？**

這一支把兩段拆開：用 GT 導出的 (nx, ny)（＝完美計數器）重切，其餘完全不變。

    oracle 格數的 F − 現行的 F  = 「切幾片」還剩多少
    切分上界        − oracle 的 F = 「切在哪」還剩多少

⚠️ oracle 格數用的是 `grid_targets`——與**訓練標籤同一個函式**。
   所以這是「計數器完美」的上界，不是「切分完美」的上界。
   質心落不進任何連通區的 GT 框在兩邊都一樣拿不到，不影響比較。
"""
from __future__ import annotations

# ⚠️ **必須早於 numpy / torch / cv2 的 import**：固定執行緒數，
#    否則同一份輸入在不同機器負載下會給出不同的數字（RESULTS.md §14.26）。
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse

import numpy as np

from pvvlm.dataset import image_path, kfold_splits, list_indices, load_split
from pvvlm.detect_classic import foreground_mask, quad_from_contour, split_uniform
from pvvlm.geometry import centroid
from pvvlm.gridcount import (
    MAX_N,
    component_crops,
    detect_panels_counted,
    dominant_angle,
    grid_targets,
)
from pvvlm.refine import EnsembleRefiner
from pvvlm.scoring import match_one_image
from pvvlm.variants import _fit_counter, _fit_refiner, _fit_segmenter_choice  # noqa: PLC2701


def detect_with_oracle_counts(root, i, modality, shapes, threshold, min_area=100,
                              open_ksize=3, min_fill=0.25, min_angle=6.0):
    """與 `detect_panels_counted` 同一條路徑，但 (nx, ny) 來自 GT。"""
    import cv2

    p = image_path(root, i, modality)
    gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    mask = foreground_mask(gray, threshold, open_ksize)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    comps = component_crops(gray, lab, stats, min_area)
    if not comps:
        return [], gray
    by_comp = {c[2][4]: [] for c in comps}
    for sh in shapes:
        cx, cy = centroid(sh.points)
        xi, yi = int(round(cx)), int(round(cy))
        if 0 <= yi < lab.shape[0] and 0 <= xi < lab.shape[1]:
            k = int(lab[yi, xi])
            if k in by_comp:
                by_comp[k].append(sh.points)
    out = []
    for patch, scal, box in comps:
        x, y, w, h, k = box
        qs = by_comp.get(k, [])
        ang = dominant_angle(qs)
        dev = min(ang, 90.0 - ang)
        t = grid_targets(qs, box, ang if dev >= min_angle else 0.0)
        sm = (lab[y : y + h, x : x + w] == k).astype(np.uint8)
        if t is None:
            # 沒有 GT 落進去 → 無從得知正確格數，退回整塊（與訓練集的處理一致）
            cnts, _ = cv2.findContours(sm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                q = quad_from_contour(max(cnts, key=cv2.contourArea))
                out.append([(px + x, py + y) for px, py in q])
            continue
        nx, ny = int(max(1, min(MAX_N, t[0]))), int(max(1, min(MAX_N, t[1])))
        if nx * ny > 1:
            pieces = split_uniform(sm, x, y, nx, ny, min_fill)
            if pieces:
                out.extend(pieces)
                continue
        cnts, _ = cv2.findContours(sm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            q = quad_from_contour(max(cnts, key=cv2.contourArea))
            out.append([(px + x, py + y) for px, py in q])
    return out, gray


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/train_set")
    ap.add_argument("--folds", type=int, default=4)
    args = ap.parse_args()

    import cv2

    idx = list_indices(args.root)
    tr, va = kfold_splits(idx, k=args.folds)[0]
    seg = _fit_segmenter_choice(args.root, set(tr))
    counter = _fit_counter(args.root, set(tr), seg, seed=0)
    ref = EnsembleRefiner([_fit_refiner(args.root, set(tr), seg, seed=k) for k in range(3)])
    print(f"折 0 驗證 {len(va)} 張", flush=True)

    S = load_split(args.root, va)
    for m in ("EO", "IR"):
        th = seg[m].get("threshold", 12)
        rs = {"現行（CNN 計數器）": [], "oracle 格數": []}
        for i in va:
            shapes = S[(i, m)].shapes
            gts = [x.points for x in shapes]
            if not gts:
                continue
            p = image_path(args.root, i, m)
            gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)

            q_now = detect_panels_counted(p, counter, m, threshold=th)
            q_orc, _ = detect_with_oracle_counts(args.root, i, m, shapes, th)
            for name, q in (("現行（CNN 計數器）", q_now), ("oracle 格數", q_orc)):
                if q:
                    q = ref.refine(gray, q, m, cv2)
                if not q:
                    rs[name].append(0.0)
                    continue
                _, r, pr = match_one_image(gts, q)
                R, P = r / len(gts), pr / len(q)
                rs[name].append(2 * P * R / (P + R) if (P + R) else 0.0)

        a, b = np.array(rs["現行（CNN 計數器）"]), np.array(rs["oracle 格數"])
        print(f"\n{m}：n={len(a)} 張（逐圖 F 的平均）")
        print(f"  現行（CNN 計數器） F = {a.mean():.4f}")
        print(f"  oracle 格數        F = {b.mean():.4f}")
        print(f"  **「切幾片」還剩      {b.mean()-a.mean():+.4f}**")
        worst = np.argsort(a)[: max(len(a) // 10, 1)]
        print(f"  最差 10% 的那群：現行 {a[worst].mean():.4f} → oracle {b[worst].mean():.4f}"
              f"（{b[worst].mean()-a[worst].mean():+.4f}）")

    print("\n讀法：差很小 → 計數已經做完了，剩下的全部是**切在哪**（格線位置），"
          "\n      那就不要再碰計數器，改攻切分的幾何表示法。")


if __name__ == "__main__":
    main()
