"""把分數拆成「切分的錯」與「分類的錯」，決定下一輪該投哪一邊。

    .venv/bin/python scripts/ceiling.py --folds 2

為什麼需要這支
--------------
2026-09-23 連續兩個分類器改動（鄰居特徵、跨模態影像特徵）都只換到 +0.0005 / +0.0015。
那通常代表**這一段已經飽和**，但也可能代表「特徵不對」。
分辨兩者的方法是量上界：**用目前的切分、但讓分類完美**。

- 上界遠高於現況 → 分類還有空間，繼續換特徵／換模型
- 上界接近現況   → 分類飽和，全部力氣轉去切分

⚠️ 這支**用 GT 當分類答案**，所以它不是一個可提交的變體，
   刻意寫成獨立腳本而不是進 `VARIANTS`，避免哪天被誤選成 production。
"""
from __future__ import annotations

# ⚠️ **必須早於 numpy / torch / cv2 的 import**：固定執行緒數，
#    否則同一份輸入在不同機器負載下會給出不同的數字（RESULTS.md §14.26）。
import pvvlm.repro  # noqa: F401  # isort: skip

from pvvlm.scene import cv_splits  # 與 gate 同一套切法（§15.6）

import argparse
import statistics

from pvvlm.dataset import MODALITY_ANOMALY, image_path, kfold_splits, list_indices, load_split
from pvvlm.detect_classic import segment_with
from pvvlm.geometry import iou
from pvvlm.scoring import PROTOCOL_FAMILY, Prediction, evaluate
from pvvlm.variants import _fit_refiner, _fit_segmenter_choice  # noqa: PLC2701


def oracle_labels(quads, shapes, anomaly, thr=0.5):
    ga = [s.points for s in shapes if s.label == anomaly]
    return [
        anomaly if max((iou(q, g) for g in ga), default=0.0) > thr else "solar_panel"
        for q in quads
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/train_set")
    ap.add_argument("--folds", type=int, default=4,
                    help="⚠️ **必須與 gate 相同**（預設 4）。"
                         "2 折的每個模型只看得到一半訓練資料，量出來的『上界』"
                         "會低於 4 折的實際分數——2026-09-24 真的發生過："
                         "solar_panel 的 2 折 oracle 上界 0.8499 低於 4 折實測 0.8618")
    ap.add_argument("--refine", action="store_true",
                    help="切分也套上學習式四角精修（= 現行 production 的切分）。"
                         "⚠️ 不加這個旗標量到的是**已經下線的**切分器的上界，"
                         "拿它來決定下一步會指錯方向")
    ap.add_argument("--ens", type=int, default=0,
                    help="精修用幾個 seed 的集成（0 = 單一模型）")
    ap.add_argument("--tight", action="store_true",
                    help="格子用 `minAreaRect`（旋轉矩形）＝ 2026-09-29 起的 production。"
                         "⚠️ 不給這個旗標量到的是**已經下線的**切分器的上界")
    ap.add_argument("--rows", action="store_true",
                    help="EO 用**階層式切格**（逐列獨立格數）＝ 2026-09-27 起的 production。"
                         "⚠️ 需要同時給 --count（橫帶計數器建立在整塊計數器之上）。"
                         "不給這個旗標量到的是**已經下線的**切分器的上界——"
                         "§14.1 就是這樣指錯了一次方向")
    ap.add_argument("--count", action="store_true",
                    help="用 CNN 計數器決定切格（= 現行 production）。"
                         "⚠️ 上界會隨著被診斷的那一段改變而失效——"
                         "2026-09-24 量到 solar_panel 的實際 F1 (0.8618) "
                         "**超過**了舊診斷給的 oracle 上界 (0.8152)，"
                         "因為那份上界是用已經被換掉的切分器量的")
    args = ap.parse_args()

    idx = list_indices(args.root)
    S = load_split(args.root, idx)

    rows = {k: [] for k in ("切分上界（框對就算對）", "oracle 分類 + 現行切分", "oracle 全部")}
    percls = {}
    for tr, va in cv_splits(args.root, idx, k=args.folds):
        seg = _fit_segmenter_choice(args.root, set(tr))
        ref = None
        if args.refine:
            if args.ens > 1:
                from pvvlm.refine import EnsembleRefiner

                ref = EnsembleRefiner([
                    _fit_refiner(args.root, set(tr), seg, seed=k) for k in range(args.ens)
                ])
            else:
                ref = _fit_refiner(args.root, set(tr), seg)
        counter = None
        strip = None
        if args.count:
            from pvvlm.variants import _fit_counter  # noqa: PLC2701

            counter = _fit_counter(args.root, set(tr), seg)
        if args.rows:
            if counter is None:
                raise SystemExit("--rows 需要同時給 --count")
            from pvvlm.variants import _fit_strip_counter  # noqa: PLC2701

            strip = {"EO": _fit_strip_counter(args.root, set(tr), seg, "EO")}
        gt, pred_oracle_cls, pred_all_panel = {}, {}, {}
        gt_all_panel = {}
        for i in va:
            for m in ("EO", "IR"):
                key = f"{m}/image/{i}.jpg"
                shapes = S[(i, m)].shapes
                an = MODALITY_ANOMALY[m]
                if strip is not None and m in strip:
                    from pvvlm.gridcount import detect_panels_rows

                    quads = detect_panels_rows(
                        image_path(args.root, i, m), counter, strip[m], m,
                        threshold=seg[m].get("threshold", 12), tight=args.tight)
                elif counter is not None:
                    from pvvlm.gridcount import detect_panels_counted

                    quads = detect_panels_counted(
                        image_path(args.root, i, m), counter, m,
                        threshold=seg[m].get("threshold", 12), tight=args.tight)
                else:
                    quads = segment_with(seg[m], image_path(args.root, i, m))
                if ref is not None and quads:
                    import cv2

                    gray = cv2.imread(image_path(args.root, i, m), cv2.IMREAD_GRAYSCALE)
                    quads = ref.refine(gray, quads, m, cv2)
                gt[key] = [Prediction(x.label, x.points, None) for x in shapes]
                # 上界 1：把所有 GT 與所有預測都當成同一類，只量「框對不對」
                gt_all_panel[key] = [Prediction("solar_panel", x.points) for x in shapes]
                pred_all_panel[key] = [Prediction("solar_panel", q) for q in quads]
                # 上界 2：框用現行切分，類別用 GT
                labs = oracle_labels(quads, shapes, an)
                pred_oracle_cls[key] = [Prediction(l, q) for l, q in zip(labs, quads)]

        rows["切分上界（框對就算對）"].append(
            statistics.fmean(
                evaluate(gt_all_panel, pred_all_panel, p)["F1_TIoU"] for p in PROTOCOL_FAMILY
            )
        )
        r = evaluate(gt, pred_oracle_cls, PROTOCOL_FAMILY[0])
        for c, v in r["per_class"].items():
            percls.setdefault(c, []).append(v)
        rows["oracle 分類 + 現行切分"].append(
            statistics.fmean(
                evaluate(gt, pred_oracle_cls, p)["F1_TIoU"] for p in PROTOCOL_FAMILY
            )
        )
        rows["oracle 全部"].append(
            statistics.fmean(evaluate(gt, gt, p)["F1_TIoU"] for p in PROTOCOL_FAMILY)
        )

    tag = ("CNN 計數器" if args.count else "啟發式切格")
    if args.rows:
        tag += " ＋ EO 階層式切格"
    if args.tight:
        tag += " ＋ 旋轉框"
    tag += " ＋ 精修" + (f"（{args.ens} seed 集成）" if args.ens > 1 else "") if args.refine else ""
    print(f"上界拆解（{args.folds} 折、全 {len(idx)} 個 index、整族協定平均 F1_TIoU、{tag}）\n")
    for k, v in rows.items():
        print(f"  {k:26s} {statistics.fmean(v):.4f} ±{statistics.pstdev(v):.4f}")
    print("\noracle 分類 + 現行切分的逐類（協定 A）")
    for c, vs in percls.items():
        # ⚠️ 某一類全折都沒有偵測時，過濾 NaN 之後會是空序列（見 evaluate._class_rpf）
        rs = [v["recall"] for v in vs if v["recall"] == v["recall"]]
        ps = [v["precision"] for v in vs if v["precision"] == v["precision"]]
        R = statistics.fmean(rs) if rs else 0.0
        P = statistics.fmean(ps) if ps else 0.0
        F = 2 * P * R / (P + R) if (P + R) else 0.0
        print(f"  {c:12s} R={R:.4f} P={P:.4f} F={F:.4f}  n_gt={sum(v['n_gt'] for v in vs)}")
    print(
        "\n讀法：『oracle 分類 + 現行切分』減掉現行 production 的 F1_TIoU"
        "\n      = 分類還剩多少空間；剩得少就把力氣轉去切分。"
        f"\n⚠️ 這份上界是用 {args.folds} 折量的——"
        "拿它跟 gate 的分數比之前，先確認兩邊的折數一樣。"
    )


if __name__ == "__main__":
    main()
