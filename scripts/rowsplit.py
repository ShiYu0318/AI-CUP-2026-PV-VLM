"""「逐列獨立格數」值得建嗎？先量它的上界（用 GT 的逐列片數）。

    .venv/bin/python scripts/rowsplit.py

背景（RESULTS.md §14.12）
-------------------------
單一 (nx, ny) 描述不了參差的陣列（上排 4 片、下排 3 片）。
那種連通區只佔 2.2%（EO）/ 4.1%（IR），卻涵蓋 **13.4% / 13.3% 的 GT 框**
——因為它們是「一整片黏在一起」的大連通區。

更有表達力的模型：先切成 ny 列，**每一列各自**切成 nx_r 行。

⚠️ 這裡用 **GT 的逐列片數**，量的是「這個表示法的上界」，不是可提交的做法。
   上界不夠高就不用去想「推論時怎麼拿到逐列片數」（那要一個階層式計數器）。
   ——§11.2 的規則：先量再建。

⚠️ 同時對 **A 群與 B 群**都量。B 群（矩形格已經表達得了）套上逐列模型
   **不應該變差**；變差就代表這個表示法本身有副作用（自由度變高、更容易亂切）。
"""
from __future__ import annotations

import argparse

import numpy as np

from pvvlm.dataset import image_path, kfold_splits, list_indices, load_split
from pvvlm.detect_classic import foreground_mask, split_uniform
from pvvlm.geometry import bbox, centroid, iou
from pvvlm.gridcount import component_crops, dominant_angle, grid_targets
from pvvlm.variants import _fit_segmenter_choice  # noqa: PLC2701


def rows_of(qs, ny):
    """把 GT 框依質心 y 分成 ny 列，回傳每列的框（由上而下）。"""
    cy = np.array([centroid(q)[1] for q in qs])
    order = np.argsort(cy)
    # ⚠️ 等量切分會在列數不等時切錯；用「相鄰間距最大的 ny-1 個斷點」分列
    sc = cy[order]
    if ny <= 1 or len(qs) <= 1:
        return [[qs[i] for i in order]]
    gaps = np.diff(sc)
    cuts = np.sort(np.argsort(gaps)[::-1][: ny - 1])
    groups, start = [], 0
    for c in cuts:
        groups.append([qs[i] for i in order[start : c + 1]])
        start = c + 1
    groups.append([qs[i] for i in order[start:]])
    return groups


def cells_per_row(sm, x, y, counts, min_fill=0.25):
    """先切 len(counts) 列，每列各自切 counts[r] 行。"""
    h, w = sm.shape
    ny = len(counts)
    out = []
    ys = [round(k * h / ny) for k in range(ny + 1)]
    for r, (a, b) in enumerate(zip(ys[:-1], ys[1:])):
        strip = sm[a:b, :]
        if strip.size == 0:
            continue
        got = split_uniform(strip, x, y + a, max(1, int(counts[r])), 1, min_fill)
        out.extend(got)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="train_set")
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
        acc = {"A": {"flat": [], "row": []}, "B": {"flat": [], "row": []}}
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
                nx, ny = int(t[0]), int(t[1])
                grp = "B" if nx * ny == len(qs) else "A"
                sm = (lab[y : y + h, x : x + w] == k).astype(np.uint8)
                flat = split_uniform(sm, x, y, nx, ny, 0.25)
                counts = [len(r) for r in rows_of(qs, ny)]
                row = cells_per_row(sm, x, y, counts)
                for g in qs:
                    acc[grp]["flat"].append(max((iou(g, c) for c in flat), default=0.0))
                    acc[grp]["row"].append(max((iou(g, c) for c in row), default=0.0))

        print(f"\n{m}")
        for grp, label in (("A", "A 群（矩形格表達不了）"), ("B", "B 群（表達得了）")):
            f = np.asarray(acc[grp]["flat"])
            r = np.asarray(acc[grp]["row"])
            if not len(f):
                continue
            print(f"  {label}  n_gt={len(f)}")
            print(f"    等分 nx×ny   IoU 中位 {np.median(f):.4f}  "
                  f">=0.5 {(f>=0.5).mean():.1%}  >=0.75 {(f>=0.75).mean():.1%}")
            print(f"    **逐列獨立**  IoU 中位 {np.median(r):.4f}  "
                  f">=0.5 {(r>=0.5).mean():.1%}  >=0.75 {(r>=0.75).mean():.1%}")
            print(f"    差（中位）   {np.median(r)-np.median(f):+.4f}")
    print("\n讀法：A 群大幅變好、B 群不變差 → 值得建階層式計數器。"
          "\n      A 群沒怎麼變好 → 參差不是靠『逐列』能描述的，換別的表示法。"
          "\n      B 群變差 → 自由度變高的副作用大於好處，整個想法作廢。")


if __name__ == "__main__":
    main()
