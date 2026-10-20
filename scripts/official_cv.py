"""官方評分＋官方分組的離線驗證（RESULTS.md §15.42、docs/07 §五）。

    # 1. 產生某一折的驗證影像（原始／假色／縮小）與 GT
    .venv-repro/bin/python scripts/official_cv.py make --fold 0
    # 2. YOLO 推論（.venv-yolo；第一輪 768、再依模組大小自動放大）
    bash：見 run_predict() 的說明，或 scripts/official_cv.sh
    # 3. 轉成提交格式並用官方評分算分
    .venv-repro/bin/python scripts/official_cv.py score --fold 0 --variant orig [--panel-conf .5 --anom-conf .25 --max-crack-scale 2.5]

驗證集的三種版本（只改影像，GT 跟著換算）：
- orig     原始影像
- palette  IR 做色盤來回（隨機對比 → inferno/hot/gnuplot2 → JPEG → 反查回灰階），模擬測試集 28.7% 的假色 IR
- zoom     影像縮成 0.4 倍貼在黑色畫布，模擬遠景（`scripts/zoomval.py` 同樣作法）

轉成提交格式時套用與正式提交相同的規則（`predictions_to_submission`）：
信心門檻、EO 不送熱點／IR 不送裂痕、異常與 panel 重疊（IoU > .5）時刪 panel、
放大倍率 > `max_crack_scale` 的影像不送裂痕（訓練集的遠景組完全沒有裂痕標註）、依跨模態規則指定成因句。
文字分：成因類別 = `scripts/reason_groups.py` 的 6 群，參考描述 = 訓練集該群的句子（只是近似，kit 第 10.3 節）。
"""
# ⚠️ 必須早於 numpy / torch / cv2（RESULTS.md §14.26）
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse
import json
import os
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, "scripts")

OUT = "cache/ocv"
LABELS = {0: "solar_panel", 1: "crack", 2: "hotspot"}
TARGET_SIDE = {"EO": 127.0, "IR": 184.0}  # 訓練集模組中位邊長（768 輸入上），與 yolo_predict --adaptive 相同


def fold_dir(fold, variant):
    return os.path.abspath(f"{OUT}/of{fold}/{variant}")


def make(a):
    from synth_anomaly import palette_roundtrip

    from pvvlm.dataset import image_path, list_indices, load_split
    from pvvlm.scene import official_cv_splits

    root = "data/train_set"
    idx = list_indices(root)
    _, va = official_cv_splits(idx)[a.fold]
    rng = np.random.default_rng(a.fold)
    for variant in ("orig", "palette", "zoom"):
        d = fold_dir(a.fold, variant)
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        gt = {}
        for m in ("EO", "IR"):
            S = load_split(root, va, modality=m)
            for i in va:
                src = os.path.abspath(str(image_path(root, i, m)))
                dst = f"{d}/{m}_{i}.jpg"
                shapes = S[(i, m)].shapes
                scale, off = 1.0, (0, 0)
                if variant == "orig" or (variant == "palette" and m == "EO"):
                    os.symlink(src, dst)
                elif variant == "palette":
                    cv2.imwrite(dst, palette_roundtrip(cv2.imread(src), rng), [cv2.IMWRITE_JPEG_QUALITY, 95])
                else:
                    im = cv2.imread(src)
                    h, w = im.shape[:2]
                    scale = 0.4
                    sm = cv2.resize(im, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
                    off = (int(rng.integers(0, w - sm.shape[1] + 1)), int(rng.integers(0, h - sm.shape[0] + 1)))
                    canvas = np.zeros_like(im)
                    canvas[off[1]:off[1] + sm.shape[0], off[0]:off[0] + sm.shape[1]] = sm
                    cv2.imwrite(dst, canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])
                gt[f"{m}_{i}"] = [{"label": s.label,
                                   "points": (np.array(s.points) * scale + off).tolist(),
                                   "reason": s.reason} for s in shapes]
        json.dump(gt, open(f"{d}/gt.json", "w"), ensure_ascii=False)
        print(f"of{a.fold} {variant}：{len(gt)} 張 → {d}")


def _scale(dets, w, modality, conf=0.5):
    """與 yolo_predict --adaptive 相同的放大倍率估計（第一輪 768 的模組中位邊長）。"""
    ds = [d for d in dets if d["c"] >= conf]
    if not ds:
        return 1.0
    side = np.median([np.sqrt(cv2.contourArea(np.asarray(d["q"], np.float32))) for d in ds]) * 768 / w
    return TARGET_SIDE[modality] / max(side, 1e-6)


def predictions_to_submission(pred, first, widths, panel_conf=0.5, anom_conf=0.25, max_crack_scale=2.5):
    """YOLO 預測（key = "EO_idx" / "IR_idx"）→ 提交格式的物件，套用正式提交的所有規則。"""
    from assign_reasons import PANEL_SPLIT, SENT

    from pvvlm.geometry import iou

    sub = {}
    for k, dets in pred.items():
        m = k.split("_", 1)[0]
        keep = [d for d in dets if d["c"] >= (anom_conf if d.get("k", 0) else panel_conf)]
        keep = [d for d in keep if not (m == "EO" and d.get("k") == 2) and not (m == "IR" and d.get("k") == 1)]
        if m == "EO" and _scale(first[k], widths[k], m) > max_crack_scale:
            keep = [d for d in keep if d.get("k") != 1]
        anom = [d for d in keep if d.get("k", 0)]
        keep = [d for d in keep if d.get("k", 0) or not any(iou(d["q"], x["q"]) > .5 for x in anom)]
        sub[k] = [{"label": LABELS[d.get("k", 0)], "points": d["q"]} for d in keep]
    for k, objs in sub.items():  # 依跨模態規則指定成因句（scripts/assign_reasons.py 的規則）
        m, i = k.split("_", 1)
        other = sub.get(("IR_" if m == "EO" else "EO_") + i, [])
        for o in objs:
            if o["label"] == "crack":
                o["reason"] = SENT["C1" if any(x["label"] == "hotspot" for x in other) else "C2"]
            elif o["label"] == "hotspot":
                panels = sum(x["label"] in ("solar_panel", "hotspot") for x in objs)
                g = "H1" if any(x["label"] == "crack" for x in other) else ("H2" if panels >= PANEL_SPLIT else "H3")
                o["reason"] = SENT[g]
    return sub


def text_scorer():
    """reason × 成因類別 → s：以訓練集該群句子為參考描述，官方尺（第 8 層＋rescale）取最高值。結果快取。"""
    from reason_groups import B8

    from pvvlm.text_score import BertScorer

    rg = json.load(open("cache/reason_groups.json"))
    sc, cache = BertScorer(layer=8), {}

    def f(reason, cat):
        if (reason, cat) not in cache:
            refs = list(rg["groups"][cat])
            v = np.array(sc.score([reason] * len(refs), refs))
            cache[(reason, cat)] = float(((v - B8) / (1 - B8)).max())
        return cache[(reason, cat)]

    return f, {r: k for k, g in rg["groups"].items() for r in g}


def score(a):
    from pvvlm.official_score import evaluate

    d = fold_dir(a.fold, a.variant)
    gt = json.load(open(f"{d}/gt.json"))
    first = {os.path.basename(k)[:-4]: v for k, v in json.load(open(f"{d}/pred768.json")).items()}
    pred = {os.path.basename(k)[:-4]: v for k, v in json.load(open(f"{d}/pred_ad.json")).items()}
    widths = {k: cv2.imread(f"{d}/{k}.jpg", cv2.IMREAD_UNCHANGED).shape[1] for k in pred}
    sub = predictions_to_submission(pred, first, widths, a.panel_conf, a.anom_conf, a.max_crack_scale)
    ts, cat_of = text_scorer()
    for objs in gt.values():
        for o in objs:
            if o["label"] in ("crack", "hotspot"):
                o["category"] = cat_of.get(o["reason"])
    r = evaluate(gt, sub, text_score=ts)
    pc = r["per_class"]
    line = (f"of{a.fold} {a.variant:7s} 總分 {r['score']:.4f}｜TIoU {r['F1_TIoU']:.4f}"
            f"（panel {pc['solar_panel']['F1']:.3f}、crack {pc['crack']['F1']:.3f}[{pc['crack']['n_gt']}/{pc['crack']['n_pred']}]"
            f"、hotspot {pc['hotspot']['F1']:.3f}[{pc['hotspot']['n_gt']}/{pc['hotspot']['n_pred']}]）"
            f"｜TEXT {r['F1_TEXT']:.3f}（raw {r['raw']:.3f}，{ {k: round(v, 2) for k, v in r['m_k'].items()} }）")
    print(line)
    return r


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("make"); m.add_argument("--fold", type=int, required=True)
    s = sp.add_parser("score"); s.add_argument("--fold", type=int, required=True)
    s.add_argument("--variant", default="orig", choices=["orig", "palette", "zoom"])
    s.add_argument("--panel-conf", type=float, default=0.5)
    s.add_argument("--anom-conf", type=float, default=0.25)
    s.add_argument("--max-crack-scale", type=float, default=2.5)
    a = ap.parse_args()
    pvvlm.repro.pin_runtime()
    make(a) if a.cmd == "make" else score(a)


if __name__ == "__main__":
    main()
