"""定位 baseline 的分數地板：零訓練古典 CV vs 各種 oracle 上界。

跑法：
    .venv/bin/python scripts/run_baselines.py --limit 200

輸出的每一列都會在整族協定上量（見 pvvlm.scoring.PROTOCOL_FAMILY），
因為官方 evaluation kit 還沒公布，**單一協定上的排名不可信**。
"""
from __future__ import annotations

# ⚠️ **必須早於 numpy / torch / cv2 的 import**：固定執行緒數，
#    否則同一份輸入在不同機器負載下會給出不同的數字（RESULTS.md §14.26）。
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse
import statistics
import time

from pvvlm.dataset import MODALITY_ANOMALY, image_path, list_indices, load_split
from pvvlm.detect_classic import detect_panels
from pvvlm.scoring import PROTOCOL_FAMILY, Prediction, evaluate


def gt_dict(S):
    return {
        f"{m}/image/{i}.jpg": [Prediction(x.label, x.points, x.reason) for x in s.shapes]
        for (i, m), s in S.items()
    }


def pred_all_panel(root, S):
    """古典 CV：所有連通區都當成 solar_panel（完全不分類異常）。"""
    out = {}
    for (i, m) in S:
        quads = detect_panels(image_path(root, i, m))
        out[f"{m}/image/{i}.jpg"] = [Prediction("solar_panel", q) for q in quads]
    return out


def pred_oracle_boxes_all_panel(S):
    """上界對照：框完全正確，但全部叫 solar_panel。量『分類』那一段值多少。"""
    return {
        f"{m}/image/{i}.jpg": [Prediction("solar_panel", x.points) for x in s.shapes]
        for (i, m), s in S.items()
    }


def pred_oracle(S):
    return gt_dict(S)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/train_set")
    ap.add_argument("--limit", type=int, default=200)
    args = ap.parse_args()

    idx = list_indices(args.root)[: args.limit]
    S = load_split(args.root, idx)
    gt = gt_dict(S)

    runs = [
        ("oracle（GT 當預測）", pred_oracle(S)),
        ("oracle 框 + 全叫 solar_panel", pred_oracle_boxes_all_panel(S)),
    ]
    t = time.time()
    runs.append(("古典 CV 連通區 → 全叫 solar_panel", pred_all_panel(args.root, S)))
    cv_sec = time.time() - t

    names = [p.name for p in PROTOCOL_FAMILY]
    print(f"資料：{len(idx)} 個 index × 2 模態 = {len(S)} 張圖")
    print(f"古典 CV 偵測耗時 {cv_sec:.1f}s（{cv_sec / len(S) * 1000:.0f} ms/圖）\n")
    head = f"{'做法':34s}" + "".join(f"{n:>17s}" for n in names) + f"{'平均':>9s}"
    print(head)
    print("-" * len(head))
    for label, pred in runs:
        vals = []
        for p in PROTOCOL_FAMILY:
            r = evaluate(gt, pred, p)
            vals.append(r["F1_TIoU"])
        print(f"{label:34s}" + "".join(f"{v:17.4f}" for v in vals) + f"{statistics.fmean(vals):9.4f}")

    print("\n各類別拆解（協定 A_tiou_macro）")
    for label, pred in runs:
        r = evaluate(gt, pred, PROTOCOL_FAMILY[0])
        print(f"  {label}")
        for c, v in r["per_class"].items():
            print(
                f"    {c:12s} R={v['recall']:.4f} P={v['precision']:.4f}"
                f"  n_gt={v['n_gt']:6d} n_det={v['n_det']:6d}"
            )


if __name__ == "__main__":
    main()
