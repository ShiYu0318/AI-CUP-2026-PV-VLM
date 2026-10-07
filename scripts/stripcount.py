"""階層式計數可行嗎？先切 ny 列，再問「這一列有幾片」——量得準不準。

    .venv/bin/python scripts/stripcount.py

背景（RESULTS.md §14.13）
-------------------------
「逐列獨立格數」的上界在 **EO** 上很高（A 群 IoU 中位 0.5694 → 0.8142），
但那是用 **GT 的逐列片數**量的。推論時要有一個能數「一條橫帶裡有幾片」的東西。

這一支量兩件事：

    1. 現成的整塊計數器直接餵橫帶（**分布外**）——準不準？
    2. 專門用橫帶訓練一個計數器——準不準？

⚠️ 這裡用 **GT 導出的 ny** 來切橫帶，刻意把問題隔離成「一列有幾片」。
   ny 本身的準確率由聯合 top-1 涵蓋（§14.10：98.5%），不重複量。

⚠️ IR 不做——§14.13 量到 IR 的 A 群套逐列反而變差（−0.0079），
   它的 `len(GT) != nx*ny` 是**陣列有缺口**不是參差。這是 EO 專屬的修法。
"""
from __future__ import annotations

# ⚠️ **必須早於 numpy / torch / cv2 的 import**：固定執行緒數，
#    否則同一份輸入在不同機器負載下會給出不同的數字（RESULTS.md §14.26）。
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse

import numpy as np

from pvvlm.dataset import image_path, kfold_splits, list_indices, load_split
from pvvlm.detect_classic import foreground_mask
from pvvlm.geometry import centroid
from pvvlm.gridcount import (
    CROP,
    GridCounter,
    component_crops,
    dominant_angle,
    grid_targets,
    rows_of,
)
from pvvlm.variants import _fit_counter, _fit_segmenter_choice  # noqa: PLC2701


def build_strip_dataset(root, indices, modality, seg_params, min_angle=6.0):
    """(橫帶 crop, 純量特徵, [nx_r-1, 0, 0])。與 `component_crops` 同一套特徵。"""
    import cv2

    idx = sorted(indices)
    S = load_split(root, idx, modality=modality)
    th = seg_params.get("threshold", 12)
    Xs, Ss, Ys = [], [], []
    for i in idx:
        p = image_path(root, i, modality)
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        mask = foreground_mask(gray, th, seg_params.get("open_ksize", 3))
        _, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        comps = component_crops(gray, lab, stats, 100)
        if not comps:
            continue
        by_comp = {c[2][4]: [] for c in comps}
        for sh in S[(i, modality)].shapes:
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
            t = grid_targets(qs, box, ang if dev >= min_angle else 0.0)
            if t is None:
                continue
            ny = int(t[1])
            counts = [len(r) for r in rows_of(qs, ny)]
            ys = [round(r * h / ny) for r in range(ny + 1)]
            for r, (a, b) in enumerate(zip(ys[:-1], ys[1:])):
                hh = b - a
                if hh < 4 or w < 4:
                    continue
                sub = gray[y + a : y + b, x : x + w]
                mm = (lab[y + a : y + b, x : x + w] == k).astype(np.float32)
                if sub.size == 0:
                    continue
                patch = cv2.resize(sub.astype(np.float32) * mm, (CROP, CROP),
                                   interpolation=cv2.INTER_AREA) / 255.0
                scal = np.array([w / max(hh, 1), np.log1p(w), np.log1p(hh),
                                 float(mm.mean())], np.float32)
                Xs.append(patch)
                Ss.append(scal)
                Ys.append([max(0, counts[r] - 1), 0, 0])
    if not Xs:
        return (np.zeros((0, CROP, CROP), np.float32),
                np.zeros((0, 4), np.float32), np.zeros((0, 3), np.int64))
    return np.stack(Xs), np.stack(Ss), np.asarray(Ys, np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/train_set")
    ap.add_argument("--folds", type=int, default=4)
    args = ap.parse_args()

    idx = list_indices(args.root)
    tr, va = kfold_splits(idx, k=args.folds)[0]
    seg = _fit_segmenter_choice(args.root, set(tr))
    m = "EO"

    print("建橫帶資料集…", flush=True)
    Xtr, Str, Ytr = build_strip_dataset(args.root, tr, m, seg[m])
    Xva, Sva, Yva = build_strip_dataset(args.root, va, m, seg[m])
    print(f"訓練橫帶 {len(Xtr)}、驗證橫帶 {len(Xva)}", flush=True)
    if len(Xva) == 0:
        return
    dist = np.bincount(Yva[:, 0] + 1, minlength=8)[:8]
    print(f"驗證橫帶的片數分布 1~7：{dist[1:8].tolist()}")

    # 1. 現成的整塊計數器（分布外）
    whole = _fit_counter(args.root, set(tr), seg, seed=0)
    P, _ = whole.predict(Xva, Sva, m)
    ood = (P[:, 0] == Yva[:, 0] + 1).mean()
    print(f"\n1. 整塊計數器直接餵橫帶（分布外）  nx 準確率 = {ood:.4f}")

    # 2. 專門用橫帶訓練
    gc = GridCounter(seed=0)
    gc.fit(Xtr, Str, Ytr, m)
    P2, _ = gc.predict(Xva, Sva, m)
    acc = (P2[:, 0] == Yva[:, 0] + 1).mean()
    print(f"2. 專用橫帶計數器                  nx 準確率 = {acc:.4f}")
    off1 = (np.abs(P2[:, 0] - (Yva[:, 0] + 1)) <= 1).mean()
    print(f"   （差 1 以內：{off1:.4f}）")

    print("\n讀法：專用計數器的準確率要接近整塊計數器的 0.9866，"
          "\n      這個表示法才值得建成變體——"
          "\n      橫帶數錯的代價比整塊數錯更大（一列錯了，整列的框全歪）。")


if __name__ == "__main__":
    main()
