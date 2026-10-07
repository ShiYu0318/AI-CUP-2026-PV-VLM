"""用真 BERTScore 量一個變體的絕對分數。

gate 預設跑 `--text bigram`（毫秒級代理指標），所以它報的總分比真值低很多。
這支把 `F1_TEXT` 用 `bert-base-chinese` 量一次，再與 gate 存下來的
逐協定 `F1_TIoU` 合成 `0.7·TIoU + 0.3·TEXT`。

    .venv/bin/python scripts/measure_bert.py --variant xseg_clf_L3

⚠️ 只跑**一次** evaluate（協定 A）收集配對到的 (預測句, 參考句)，
   不是每個協定各跑一次——文字分只跟配對有關，
   而六個協定的配對差異對文字分的影響遠小於它的量測成本。
"""
from __future__ import annotations

# ⚠️ **必須早於 numpy / torch / cv2 的 import**：固定執行緒數，
#    否則同一份輸入在不同機器負載下會給出不同的數字（RESULTS.md §14.26）。
import pvvlm.repro  # noqa: F401  # isort: skip

from pvvlm.scene import cv_splits  # 與 gate 同一套切法（§15.6）

import argparse
import json
import os
import statistics

from pvvlm.dataset import image_path, kfold_splits, list_indices, load_split
from pvvlm.scoring import PROTOCOL_FAMILY, Prediction, evaluate
from pvvlm.text_score import BertScorer
from pvvlm.variants import VARIANTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/train_set")
    ap.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--eval-json", default=None,
                    help="gate 存的 per_protocol F1_TIoU；預設 cache/eval_<variant>.json")
    args = ap.parse_args()

    # ⚠️ 環境變數擋 BLAS/OpenMP，這一行擋 torch 與 OpenCV 的執行緒池。
    pvvlm.repro.pin_runtime()

    idx = list_indices(args.root)
    S = load_split(args.root, idx)
    pairs = []
    tiou_a = []
    percls = {}
    for tr, va in cv_splits(args.root, idx, k=args.folds):
        pipe = VARIANTS[args.variant](root=args.root, train_indices=set(tr))
        gt, pred = {}, {}
        for i in va:
            eo, ir = pipe.predict_pair(image_path(args.root, i, "EO"),
                                       image_path(args.root, i, "IR"))
            for m, ps in (("EO", eo), ("IR", ir)):
                k = f"{m}/image/{i}.jpg"
                gt[k] = [Prediction(x.label, x.points, x.reason) for x in S[(i, m)].shapes]
                pred[k] = ps
        fold_pairs = []
        r = evaluate(gt, pred, PROTOCOL_FAMILY[0],
                     text_fn=lambda h, x: (fold_pairs.append((h, x)), 0.0)[1])
        tiou_a.append(r["F1_TIoU"])
        for c, v in r["per_class"].items():
            percls.setdefault(c, []).append(v)
        pairs.append(fold_pairs)
        print(f"fold: {len(fold_pairs)} 個配對文字、F1_TIoU(A)={r['F1_TIoU']:.4f}", flush=True)

    bs = BertScorer()
    text = []
    for fold_pairs in pairs:
        if not fold_pairs:
            text.append(0.0)
            continue
        hyps = [h for h, _ in fold_pairs]
        refs = [x for _, x in fold_pairs]
        vals = []
        for i in range(0, len(hyps), 64):
            vals += bs.score(hyps[i : i + 64], refs[i : i + 64])
        text.append(statistics.fmean(vals))
    f_text = statistics.fmean(text)

    ej = args.eval_json or os.path.join("cache", f"eval_{args.variant}.json")
    per_proto = None
    if os.path.exists(ej):
        with open(ej, encoding="utf-8") as f:
            per_proto = json.load(f).get("per_protocol")

    print(f"\n變體 {args.variant}｜{args.folds} 折｜全 {len(idx)} 個 index")
    print(f"F1_TEXT（bert-base-chinese）= {f_text:.4f} ±{statistics.pstdev(text):.4f}")
    print(f"協定 A F1_TIoU              = {statistics.fmean(tiou_a):.4f} "
          f"±{statistics.pstdev(tiou_a):.4f}")
    if per_proto:
        tot = {k: 0.7 * v + 0.3 * f_text for k, v in per_proto.items()}
        print("\n逐協定的總分（0.7·TIoU + 0.3·真 BERTScore）")
        for k, v in per_proto.items():
            print(f"  {k:26s} TIoU={v:.4f}  F1={tot[k]:.4f}")
        print(f"\n整族平均 F1 = {statistics.fmean(tot.values()):.4f}")
    else:
        print(f"（找不到 {ej}，只報協定 A：F1 = {0.7 * statistics.fmean(tiou_a) + 0.3 * f_text:.4f}）")
    print("\n逐類（協定 A、4 折平均）")
    for c, vs in percls.items():
        R = statistics.fmean(v["recall"] for v in vs if v["recall"] == v["recall"])
        P = statistics.fmean(v["precision"] for v in vs if v["precision"] == v["precision"])
        F = 2 * P * R / (P + R) if (P + R) else 0.0
        print(f"  {c:12s} R={R:.4f} P={P:.4f} F={F:.4f}  "
              f"n_gt={sum(v['n_gt'] for v in vs)} n_det={sum(v['n_det'] for v in vs)}")


if __name__ == "__main__":
    main()
