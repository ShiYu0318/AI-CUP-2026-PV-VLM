"""旋轉切分有沒有用？把驗證集分成「斜向」與「軸對齊」兩群分別量。

    .venv/bin/python scripts/rotcheck.py

整體量測只給出 +0.003（EO）/ +0.001（IR），但斜向影像只佔約 10%——
**整體平均會把它稀釋掉**。這支分群量，好分辨三件事：

1. 機制有效但被稀釋（斜向那群大幅改善）→ 值得送 gate
2. 斜向那群也沒用 → 旋轉不是真正的瓶頸，診斷指錯了
3. targets 改成旋轉座標反而傷了軸對齊那群 → targets 要改回去、只在推論時旋轉

三種的下一步完全不同，所以要先分清楚再動手。
"""
from __future__ import annotations

# ⚠️ **必須早於 numpy / torch / cv2 的 import**：固定執行緒數，
#    否則同一份輸入在不同機器負載下會給出不同的數字（RESULTS.md §14.26）。
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse

import numpy as np

from pvvlm.dataset import image_path, kfold_splits, list_indices, load_split
from pvvlm.gridcount import GridCounter, build_grid_dataset, detect_panels_counted, dominant_angle
from pvvlm.scoring import match_one_image
from pvvlm.variants import _fit_counter, _fit_segmenter_choice  # noqa: PLC2701


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/train_set")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--split-deg", type=float, default=10.0)
    args = ap.parse_args()

    idx = list_indices(args.root)
    tr, va = kfold_splits(idx, k=args.folds)[0]
    seg = _fit_segmenter_choice(args.root, set(tr))

    for mod in ("EO", "IR"):
        X, S, Y = build_grid_dataset(args.root, tr, mod, seg[mod])
        gc = GridCounter()
        gc.fit(X, S, Y, mod)
        Xv, Sv, Yv = build_grid_dataset(args.root, va, mod, seg[mod])
        P, _ = gc.predict(Xv, Sv, mod)
        ok = ((P[:, 0] == Yv[:, 0] + 1) & (P[:, 1] == Yv[:, 1] + 1)).mean()
        print(f"{mod} 格數準確率（角度頭關閉、targets 在旋轉座標下）: {ok:.4f}", flush=True)

    counter = _fit_counter(args.root, set(tr), seg)
    S = load_split(args.root, va)
    for mod in ("EO", "IR"):
        tilted_key = f"斜向(>={args.split_deg:.0f}deg)"
        groups = {tilted_key: [], "軸對齊": []}
        for i in va:
            a = [dominant_angle([s.points]) for s in S[(i, mod)].shapes]
            if not a:
                continue
            med = float(np.median(a))
            dev = min(med, 90 - med)
            groups[tilted_key if dev >= args.split_deg else "軸對齊"].append(i)
        for gname, ids in groups.items():
            if not ids:
                continue
            for ua in (False, True):
                rs = ps = 0.0
                n_gt = n_det = 0
                for i in ids:
                    gts = [x.points for x in S[(i, mod)].shapes]
                    d = detect_panels_counted(
                        image_path(args.root, i, mod), counter, mod,
                        threshold=seg[mod].get("threshold", 12), use_angle=ua)
                    _, r, p = match_one_image(gts, d)
                    rs += r
                    ps += p
                    n_gt += len(gts)
                    n_det += len(d)
                R = rs / n_gt if n_gt else 0.0
                Pr = ps / n_det if n_det else 0.0
                F = 2 * Pr * R / (Pr + R) if (Pr + R) else 0.0
                print(f"{mod} {gname:16s} n_img={len(ids):3d} 旋轉切分={str(ua):5s}: "
                      f"F={F:.4f} R={R:.4f} P={Pr:.4f} n_det={n_det}/{n_gt}", flush=True)


if __name__ == "__main__":
    main()
