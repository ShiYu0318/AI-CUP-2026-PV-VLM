"""官方 TIoU 的損失拆解：每一類的 F1 掉在哪裡（RESULTS.md §15.65）。

    .venv-repro/bin/python scripts/error_breakdown.py                      # 4 個官方折 × orig／palette／zoom
    .venv-repro/bin/python scripts/error_breakdown.py --variants orig --folds 0 1
    .venv-repro/bin/python scripts/error_breakdown.py --split scene --tag base --folds 0 1   # 裂痕：官方分組上一個都判不出來（§15.42）

計分邏輯與 `pvvlm.official_score._image_class` 相同（kit 第 5 節），只是逐一記下每個 GT 的 r 與每個預測的 s：
- 召回端：漏框（沒有任何預測碰到）、有框到但不緊（r = IoU × 覆蓋 < 1）
- 精確端：誤報（碰不到任何 GT）、重複（同一 GT 的非最高分預測，記 0）、蓋到別片（o）、IoU 不足
- 假設分析：只修好其中一項時 F1 會是多少（其他不變）
預測沿用 `official_cv.py score` 的轉換（同一份 `postprocess.build`）。
"""
# ⚠️ 必須早於 numpy / torch / cv2（RESULTS.md §14.26）
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse
import json
import os
import sys
from collections import defaultdict

import cv2
from shapely.ops import unary_union

sys.path.insert(0, "scripts")

CLASSES = ("solar_panel", "crack", "hotspot")


def items(gts, preds):
    """單張影像、單一類別 → (每個 GT 的 (r, 有沒有被碰到), 每個預測的 (s, iou, o, 種類))。"""
    from pvvlm.official_score import _iou

    inter = [[g.intersection(p).area if g is not None and p is not None and g.intersects(p) else 0.0
              for p in preds] for g in gts]
    gt_out = []
    for i, g in enumerate(gts):
        if g is None:
            continue
        j = max(range(len(preds)), key=lambda j: inter[i][j], default=None)
        if j is None or inter[i][j] <= 0:
            gt_out.append((0.0, False))
        else:
            gt_out.append((_iou(g, preds[j], inter[i][j]) * inter[i][j] / g.area, True))
    s, iou, ovl, target = [0.0] * len(preds), [0.0] * len(preds), [0.0] * len(preds), [None] * len(preds)
    for j, p in enumerate(preds):
        if p is None:
            continue
        i = max(range(len(gts)), key=lambda i: inter[i][j], default=None)
        if i is None or inter[i][j] <= 0:
            continue
        others = [gts[k] for k in range(len(gts)) if k != i and gts[k] is not None and inter[k][j] > 0]
        o = p.intersection(unary_union(others)).difference(gts[i]).area / p.area if others else 0.0
        iou[j], ovl[j], target[j] = _iou(p, gts[i], inter[i][j]), o, i
        s[j] = iou[j] * (1 - o)
    keep = {}
    for j, t in enumerate(target):
        if t is not None and (t not in keep or s[j] > s[keep[t]]):
            keep[t] = j
    kept = set(keep.values())
    pred_out = [(s[j], iou[j], ovl[j], "fp" if target[j] is None else ("kept" if j in kept else "dup"))
                for j in range(len(preds))]
    return gt_out, pred_out


def f1(r_sum, n_gt, s_sum, n_pred):
    rec, prec = (r_sum / n_gt if n_gt else 0), (s_sum / n_pred if n_pred else 0)
    return 2 * rec * prec / (rec + prec) if rec + prec else 0.0


def breakdown(gt_list, pred_list):
    """gt_list：[(r, touched)]；pred_list：[(s, iou, o, kind)] → 指標與假設分析。"""
    n_gt, n_pred = len(gt_list), len(pred_list)
    r_sum = sum(r for r, _ in gt_list)
    kept = [p for p in pred_list if p[3] == "kept"]
    s_sum = sum(p[0] for p in kept)
    touched = [r for r, t in gt_list if t]
    base = f1(r_sum, n_gt, s_sum, n_pred)
    mean_r = sum(touched) / len(touched) if touched else 0
    return {
        "n_gt": n_gt, "n_pred": n_pred, "F1": base,
        "漏框%": 100 * (n_gt - len(touched)) / max(n_gt, 1),
        "框到的平均r": mean_r,
        "誤報%": 100 * sum(p[3] == "fp" for p in pred_list) / max(n_pred, 1),
        "重複%": 100 * sum(p[3] == "dup" for p in pred_list) / max(n_pred, 1),
        "保留的平均IoU": sum(p[1] for p in kept) / max(len(kept), 1),
        "保留的平均o": sum(p[2] for p in kept) / max(len(kept), 1),
        # 假設分析：只修好一項
        "→無漏框": f1(r_sum + (n_gt - len(touched)) * mean_r, n_gt, s_sum, n_pred),
        "→無誤報重複": f1(r_sum, n_gt, s_sum, len(kept)),
        "→框完美": f1(len(touched), n_gt, len(kept), n_pred),
        "→無蓋到別片": f1(r_sum, n_gt, sum(p[1] for p in kept), n_pred),
    }


def load_fold(fold, variant, a):
    from official_cv import fold_dir

    from pvvlm.official_score import to_polygon
    from pvvlm.postprocess import build

    d = fold_dir(fold, variant, a.split)
    pd = os.path.join(d, a.tag) if a.tag else d
    gt = json.load(open(f"{d}/gt.json"))
    first = {os.path.basename(k)[:-4]: v for k, v in json.load(open(f"{pd}/pred768.json")).items()}
    pred = {os.path.basename(k)[:-4]: v for k, v in json.load(open(f"{pd}/pred_ad.json")).items()}
    widths = {k: cv2.imread(f"{d}/{k}.jpg", cv2.IMREAD_UNCHANGED).shape[1] for k in pred}
    sub = build(pred, first, widths,
                pair_of=lambda k: ("IR_" if k.startswith("EO_") else "EO_") + k.split("_", 1)[1],
                modality_of=lambda k: k.split("_", 1)[0],
                panel_conf=a.panel_conf, anom_conf=a.anom_conf, max_crack_scale=a.max_crack_scale)
    out = defaultdict(lambda: ([], []))
    for k in gt:
        mod = k.split("_", 1)[0]
        for c in CLASSES:
            g = [to_polygon(o["points"]) for o in gt[k] if o["label"] == c]
            p = [to_polygon(o["points"]) for o in sub.get(k, []) if o["label"] == c]
            go, po = items(g, p)
            for key in (c, f"{c}/{mod}"):
                out[key][0].extend(go)
                out[key][1].extend(po)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--variants", nargs="+", default=["orig", "palette", "zoom"])
    ap.add_argument("--split", choices=["official", "scene"], default="official")
    ap.add_argument("--tag", default="", help="預測在 <版本>/<tag>/ 底下")
    ap.add_argument("--panel-conf", type=float, default=0.5)
    ap.add_argument("--anom-conf", type=float, default=0.25)
    ap.add_argument("--max-crack-scale", type=float, default=2.5)
    ap.add_argument("--json", default="", help="另存完整結果")
    a = ap.parse_args()
    pvvlm.repro.pin_runtime()
    sys.path.insert(0, "src")
    rows = {}
    for v in a.variants:
        allf = defaultdict(lambda: ([], []))
        for f in a.folds:
            for key, (g, p) in load_fold(f, v, a).items():
                rows[f"{a.split[:2]}{f}/{v}/{key}"] = breakdown(g, p)
                allf[key][0].extend(g)
                allf[key][1].extend(p)
        for key, (g, p) in allf.items():
            rows[f"all/{v}/{key}"] = breakdown(g, p)
    cols = ["n_gt", "n_pred", "F1", "漏框%", "框到的平均r", "誤報%", "重複%", "保留的平均IoU", "保留的平均o",
            "→無漏框", "→無誤報重複", "→框完美", "→無蓋到別片"]
    print("\t".join(["切片"] + cols))
    for name, r in sorted(rows.items()):
        if "/hotspot/EO" in name or "/crack/IR" in name:
            continue
        print("\t".join([name] + [f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols]))
    if a.json:
        json.dump(rows, open(a.json, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
