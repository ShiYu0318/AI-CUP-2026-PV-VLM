"""格子的框該用軸對齊外接框還是 minAreaRect？先在 GT 上量，再決定要不要建變體。

    .venv/bin/python scripts/tightbox.py

背景（RESULTS.md §14.12、§14.41）
---------------------------------
切分還剩 +0.0927（分類只剩 +0.0137，6.8 倍）。
§14.12 定位到具體位置：能被矩形格表達的框裡，**IoU≥0.9 的只有
76.9%（EO）/ 58.1%（IR）**——框不夠貼，而 TIoU 的 `Ot` 項正是罰這個。

`split_uniform` 取的是每個格子遮罩的**軸對齊外接框**。
對斜向模組來說那個框必然偏大（外接框包含模組之外的空白）。
`cv2.minAreaRect` 給的是**最小面積的旋轉矩形**，理論上更貼。

⚠️ 但更貼不一定更好：模組本身可能不是完美矩形，minAreaRect 會被
   遮罩的雜訊角落拉歪。所以要量，不能推論。

⚠️ 這裡用 **oracle 格數**（GT 導出的 nx, ny）把「切幾片」的誤差排除掉，
   只比較「同一個格子，兩種取框方式」——否則會把計數誤差算進來。
"""
from __future__ import annotations

# ⚠️ 必須早於 numpy / torch / cv2（RESULTS.md §14.26）
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/train_set")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--min-angle", type=float, default=6.0)
    args = ap.parse_args()

    import cv2

    from pvvlm.dataset import image_path, kfold_splits, list_indices, load_split
    from pvvlm.detect_classic import foreground_mask
    from pvvlm.geometry import centroid, iou
    from pvvlm.gridcount import component_crops, dominant_angle, grid_targets
    from pvvlm.variants import _fit_segmenter_choice  # noqa: PLC2701

    idx = list_indices(args.root)
    tr, va = kfold_splits(idx, k=args.folds)[0]
    seg = _fit_segmenter_choice(args.root, set(tr))
    S = load_split(args.root, va)
    print(f"折 0 驗證 {len(va)} 張（oracle 格數，只比取框方式）", flush=True)

    for m in ("EO", "IR"):
        th = seg[m].get("threshold", 12)
        res = {"軸對齊外接框": [], "minAreaRect": []}
        tilt = []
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
            by = {c[2][4]: [] for c in comps}
            for sh in S[(i, m)].shapes:
                cx, cy = centroid(sh.points)
                xi, yi = int(round(cx)), int(round(cy))
                if 0 <= yi < lab.shape[0] and 0 <= xi < lab.shape[1]:
                    k = int(lab[yi, xi])
                    if k in by:
                        by[k].append(sh.points)
            for _pa, _sc, box in comps:
                x, y, w, h, k = box
                qs = by.get(k, [])
                if not qs:
                    continue
                ang = dominant_angle(qs)
                dev = min(ang, 90.0 - ang)
                t = grid_targets(qs, box, ang if dev >= args.min_angle else 0.0)
                if t is None:
                    continue
                nx, ny = int(t[0]), int(t[1])
                sm = (lab[y : y + h, x : x + w] == k).astype(np.uint8)
                ys = [round(r * h / ny) for r in range(ny + 1)]
                xs = [round(c * w / nx) for c in range(nx + 1)]
                cells_bb, cells_mr = [], []
                for a, b in zip(ys[:-1], ys[1:]):
                    for c, d in zip(xs[:-1], xs[1:]):
                        sub = sm[a:b, c:d]
                        if sub.size == 0 or sub.mean() < 0.25:
                            continue
                        ry = np.where(sub.any(1))[0]
                        rx = np.where(sub.any(0))[0]
                        if len(ry) < 2 or len(rx) < 2:
                            continue
                        y0, y1 = a + int(ry[0]), a + int(ry[-1]) + 1
                        x0, x1 = c + int(rx[0]), c + int(rx[-1]) + 1
                        cells_bb.append([(float(x + x0), float(y + y0)),
                                         (float(x + x1), float(y + y0)),
                                         (float(x + x1), float(y + y1)),
                                         (float(x + x0), float(y + y1))])
                        pts = cv2.findNonZero(sub)
                        if pts is None or len(pts) < 4:
                            cells_mr.append(cells_bb[-1])
                            continue
                        bx = cv2.boxPoints(cv2.minAreaRect(pts))
                        cells_mr.append([(float(px + c + x), float(py + a + y))
                                         for px, py in bx])
                if not cells_bb:
                    continue
                tilt.append(dev)
                for g in qs:
                    res["軸對齊外接框"].append(
                        max((iou(g, q) for q in cells_bb), default=0.0))
                    res["minAreaRect"].append(
                        max((iou(g, q) for q in cells_mr), default=0.0))

        print(f"\n{m}：GT 框 n={len(res['軸對齊外接框'])}")
        for name, v in res.items():
            a = np.asarray(v)
            print(f"  {name:14s} IoU 中位 {np.median(a):.4f}  平均 {a.mean():.4f}  "
                  f">=0.75 {(a>=0.75).mean():.1%}  >=0.9 {(a>=0.9).mean():.1%}")
        d = np.asarray(res["minAreaRect"]) - np.asarray(res["軸對齊外接框"])
        print(f"  差（minAreaRect − 外接框）：中位 {np.median(d):+.4f}、"
              f"平均 {d.mean():+.4f}、變好的比例 {(d>0).mean():.1%}")
    print("\n讀法：minAreaRect 明顯更貼（尤其 IoU>=0.9 的比例）→ 值得建變體。"
          "\n      差不多或更差 → 模組遮罩本來就接近軸對齊，旋轉矩形只是被雜訊拉歪。")


if __name__ == "__main__":
    main()
