"""gate：把一個管線變體放在誠實協定下量，回報整族協定的端到端分數。

    .venv/bin/python scripts/evaluate.py --variant classic_L1 --folds 4

誠實協定（沒照這個量的數字不准進 RESULTS.md）
---------------------------------------------
1. **image-disjoint 切分**，EO 與 IR 一起走（同 index 是同一個場景，分開切會洩漏）
2. **整族協定**（`PROTOCOL_FAMILY` 六把尺），回報每一把 + 平均
3. **模板庫只在訓練折上建**，驗證折作答
4. 文字分用真 BERTScore（`--text bert`）或代理指標（`--text bigram`，預設）
5. 至少 4 折，回報平均 ±標準差

⚠️ 量的是**端到端 F1**，不是某一段自己的指標。
   切分 recall 變好但框變鬆時，TIoU 的 Ot 項會把增益吃掉——
   只量切分 recall 會做出錯誤決定。
"""
from __future__ import annotations

# ⚠️ **必須是第一個 pvvlm import**：它設定 OMP/BLAS 的執行緒數環境變數，
#    而那些變數只在 numpy / torch / cv2 被 import 之前設定才有效。
#    沒有它的話，同一個變體跑兩次會差 ~0.001（與 FLOOR 同量級，見 §14.26）。
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse
import json
import statistics
import sys

from pvvlm import experiment_log as xlog
from pvvlm.dataset import image_path, kfold_splits, list_indices, load_split
from pvvlm.pipeline import Pipeline, medoid_bank
from pvvlm.scoring import PROTOCOL_FAMILY, Prediction, evaluate
from pvvlm.text_score import BertScorer, bigram_f1, char_f1
from pvvlm.variants import VARIANTS


def gt_dict(S):
    return {
        f"{m}/image/{i}.jpg": [Prediction(x.label, x.points, x.reason) for x in s.shapes]
        for (i, m), s in S.items()
    }


def run_fold(root, S, train_idx, val_idx, variant, text_fn, seed=0):
    build = VARIANTS[variant]
    pipe: Pipeline = build(root=root, train_indices=set(train_idx), seed=seed)
    gt, pred = {}, {}
    for i in val_idx:
        # ⚠️ 走 predict_pair，讓跨模態規則吃**自己對 EO 的預測**而不是 GT。
        #    用 GT 量出來的增益在測試集上不存在。
        eo, ir = pipe.predict_pair(image_path(root, i, "EO"), image_path(root, i, "IR"))
        for m, ps in (("EO", eo), ("IR", ir)):
            key = f"{m}/image/{i}.jpg"
            gt[key] = [Prediction(x.label, x.points, x.reason) for x in S[(i, m)].shapes]
            pred[key] = ps
    return gt, pred


def _class_rpf(vs):
    """逐類的 (R, P, F)，**與 `ceiling.py` 用同一套彙總**。

    ⚠️ 先把各折的 recall / precision 各自平均，再由兩者合成 F——
       不是把各折的 F 平均。兩邊必須一致，逐類上界相減才有意義。
    """
    # ⚠️ 某一類在所有折都沒有偵測時 precision 全是 NaN，過濾完會是空序列。
    #    `ceiling.py` 沒踩到只是因為 oracle 標籤保證每一類都有偵測。
    rs = [v["recall"] for v in vs if v["recall"] == v["recall"]]
    ps = [v["precision"] for v in vs if v["precision"] == v["precision"]]
    R = statistics.fmean(rs) if rs else 0.0
    P = statistics.fmean(ps) if ps else 0.0
    F = 2 * P * R / (P + R) if (P + R) else 0.0
    return R, P, F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/train_set")
    ap.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42, help="切分 seed")
    ap.add_argument("--split", choices=["scene", "index"], default=None,
                    help="交叉驗證切法。預設＝場景分組（scene）。⚠️ index 有近乎重複影格的"
                         "洩漏（RESULTS.md §15.5），只為重現舊數字保留")
    ap.add_argument("--scene-tau", type=float, default=None,
                    help="場景分組的相似度門檻（預設 0.90，見 §15.6）")
    ap.add_argument("--clf-seed", type=int, default=0,
                    help="分類器的 random_state。**訓練式變體的 FLOOR 校準要換這個**——"
                         "切分 seed 的變異只有 0.0003，量不到權重初始化的雜訊")
    ap.add_argument("--limit", type=int, default=0, help="只用前 N 個 index（快速冒煙測試）")
    ap.add_argument("--only-fold", type=int, default=None,
                    help="只跑第 K 折（模型只有單折時用，例如 YOLO 的 fold0；不進 gate）")
    ap.add_argument("--text", choices=["bigram", "char", "bert", "none"], default="bigram")
    ap.add_argument("--log", default=xlog.DEFAULT_PATH)
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    # ⚠️ 環境變數擋 BLAS/OpenMP，這一行擋 torch 與 OpenCV 自己的執行緒池。
    #    兩者都要，缺一個就還是不可重現（§14.26）。
    pvvlm.repro.pin_runtime()

    idx = list_indices(args.root)
    if args.limit:
        idx = idx[: args.limit]
    S = load_split(args.root, idx)

    if args.text == "none":
        text_fn = None
    elif args.text == "bert":
        text_fn = BertScorer()
    else:
        text_fn = bigram_f1 if args.text == "bigram" else char_f1

    per_proto = {p.name: [] for p in PROTOCOL_FAMILY}
    per_class = {}
    fold_class = []
    per_total = {p.name: [] for p in PROTOCOL_FAMILY}
    text_vals = []
    with xlog.Timer() as timer:
        from pvvlm.scene import DEFAULT_SPLIT, DEFAULT_TAU, cv_splits

        args.split = args.split or DEFAULT_SPLIT
        args.scene_tau = DEFAULT_TAU if args.scene_tau is None else args.scene_tau
        for fk, (tr, va) in enumerate(cv_splits(args.root, idx, k=args.folds, seed=args.seed,
                                                split=args.split, tau=args.scene_tau)):
            if args.only_fold is not None and fk != args.only_fold:
                continue
            gt, pred = run_fold(args.root, S, tr, va, args.variant, text_fn,
                                seed=args.clf_seed)
            for p in PROTOCOL_FAMILY:
                r = evaluate(gt, pred, p, text_fn)
                per_proto[p.name].append(r["F1_TIoU"])
                # 文字分沒配對到時是 0（見 scoring.evaluate 的註解），
                # 所以每個變體一律回報同一把尺：0.7·TIoU + 0.3·TEXT。
                per_total[p.name].append(r["F1"])
                if p is PROTOCOL_FAMILY[0]:
                    text_vals.append(r["F1_TEXT"])
                    # 逐類（協定 A）：上界診斷要拿它去比，才知道剩下的空間
                    # 落在哪一類。⚠️ 只在協定 A 上收，與 ceiling.py 同一把尺。
                    for c, v in r["per_class"].items():
                        per_class.setdefault(c, []).append(v)
                    # ⚠️ 逐折也要留：折間變異可以大到把「四折平均」與
                    #    「某一折的上界」混為一談（§14.37 就是這樣誤判了 +0.048）。
                    fold_class.append({
                        c: {"recall": v["recall"], "precision": v["precision"]}
                        for c, v in r["per_class"].items()
                    })

    fam_mean = statistics.fmean(statistics.fmean(v) for v in per_proto.values())
    fam_total = (
        statistics.fmean(statistics.fmean(v) for v in per_total.values() if v)
        if any(per_total.values())
        else float("nan")
    )

    print(f"變體 {args.variant}｜{args.folds} 折｜{len(idx)} 個 index｜文字分 {args.text}")
    print(f"GATE_VERSION = {xlog.GATE_VERSION}\n")
    print(f"{'協定':26s} {'F1_TIoU':>9s} {'±std':>8s} {'F1(含文字)':>12s}")
    for p in PROTOCOL_FAMILY:
        v = per_proto[p.name]
        t = per_total[p.name]
        tv = f"{statistics.fmean(t):12.4f}" if t else f"{'—':>12s}"
        print(f"{p.name:26s} {statistics.fmean(v):9.4f} {statistics.pstdev(v):8.4f}{tv}")
    print(f"\n{'整族平均 F1_TIoU':26s} {fam_mean:9.4f}")
    if text_vals:
        print(f"{'F1_TEXT':26s} {statistics.fmean(text_vals):9.4f}")
        print(f"{'整族平均 F1（0.7/0.3）':26s} {fam_total:9.4f}")
    if fold_class:
        print("\n逐折的 F（協定 A）——折間變異")
        cls = sorted(fold_class[0])
        print("  " + "".join(f"{c:>14s}" for c in cls))
        for k, fc in enumerate(fold_class):
            row = []
            for c in cls:
                R, P = fc[c]["recall"], fc[c]["precision"]
                F = 2 * P * R / (P + R) if (P + R) and R == R and P == P else float("nan")
                row.append(f"{F:14.4f}")
            print(f"  折{k} " + "".join(row))
    if per_class:
        print("\n逐類（協定 A）")
        for c, vs in sorted(per_class.items()):
            R, P, F = _class_rpf(vs)
            print(f"  {c:14s} R={R:.4f} P={P:.4f} F={F:.4f}  "
                  f"n_gt={sum(v['n_gt'] for v in vs)}")
    print(f"{'機器時間（分）':26s} {timer.minutes:9.1f}")

    result = {
        "variant": args.variant,
        "gate_version": xlog.GATE_VERSION,
        "folds": args.folds,
        "split": args.split,
        "scene_tau": args.scene_tau,
        "seed": args.seed,
        "clf_seed": args.clf_seed,
        "family_mean_tiou": fam_mean,
        "family_mean_total": fam_total,
        "f1_text": statistics.fmean(text_vals) if text_vals else None,
        "per_protocol": {k: statistics.fmean(v) for k, v in per_proto.items()},
        "per_protocol_std": {k: statistics.pstdev(v) for k, v in per_proto.items()},
        # ⚠️ 逐類只在**協定 A** 上量，與 `ceiling.py` 的逐類輸出同一把尺，
        #    兩邊才能相減得出「這一類的分類還剩多少空間」。
        # 逐折的逐類（協定 A）——比較「某一折的診斷」與「四折平均」時一定要看它
        "per_fold_class_protocol_a": fold_class,
        "per_class_protocol_a": {
            c: dict(zip(("recall", "precision", "F"), _class_rpf(vs)))
            for c, vs in per_class.items()
        },
        "minutes": timer.minutes,
    }
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
    if not args.no_log:
        xlog.append(
            args.log,
            name=args.variant,
            stage="end2end",
            score=fam_total if fam_total == fam_total else fam_mean,
            std=statistics.fmean(statistics.pstdev(v) for v in per_proto.values()),
            minutes=timer.minutes,
            protocol_scores=result["per_protocol"],
            note=f"folds={args.folds} seed={args.seed} clf_seed={args.clf_seed} "
                 f"text={args.text}",
        )
    return result


if __name__ == "__main__":
    sys.exit(0 if main() else 0)
