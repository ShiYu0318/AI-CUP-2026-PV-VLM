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

轉成提交格式時套用與正式提交**同一份**規則（`src/pvvlm/postprocess.py`）：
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


def fold_dir(fold, variant, split="official"):
    """official：官方 12 組切的 4 折（cache/ocv/of*）；scene：我們的細分場景分組 τ=.90（cache/ocv/sc*，§15.43）。"""
    return os.path.abspath(f"{OUT}/{'of' if split == 'official' else 'sc'}{fold}/{variant}")


def make(a):
    from synth_anomaly import palette_roundtrip

    from pvvlm.dataset import image_path, list_indices, load_split
    from pvvlm.scene import official_cv_splits

    root = "data/train_set"
    idx = list_indices(root)
    if a.split == "official":
        _, va = official_cv_splits(idx)[a.fold]
    else:
        from pvvlm.scene import cv_splits

        _, va = cv_splits(root, idx, k=4)[a.fold]
    rng = np.random.default_rng(a.fold)
    for variant in ("orig", "palette", "zoom"):
        d = fold_dir(a.fold, variant, a.split)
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
        print(f"{a.split}{a.fold} {variant}：{len(gt)} 張 → {d}")


def text_scorer():
    """reason × 成因類別 → s：以訓練集該群句子為參考描述，官方尺（第 8 層＋rescale）取最高值。結果快取。"""
    from reason_groups import B8

    from pvvlm.text_score import BertScorer

    rg = json.load(open("cache/text/reason_groups.json"))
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

    d = fold_dir(a.fold, a.variant, a.split)
    pd = os.path.join(d, a.tag) if a.tag else d
    gt = json.load(open(f"{d}/gt.json"))
    first = {os.path.basename(k)[:-4]: v for k, v in json.load(open(f"{pd}/pred768.json")).items()}
    pred = {os.path.basename(k)[:-4]: v for k, v in json.load(open(f"{pd}/pred_ad.json")).items()}
    widths = {k: cv2.imread(f"{d}/{k}.jpg", cv2.IMREAD_UNCHANGED).shape[1] for k in pred}
    from pvvlm.postprocess import build

    sub = build(pred, first, widths,
                pair_of=lambda k: ("IR_" if k.startswith("EO_") else "EO_") + k.split("_", 1)[1],
                modality_of=lambda k: k.split("_", 1)[0],
                panel_conf=a.panel_conf, anom_conf=a.anom_conf, max_crack_scale=a.max_crack_scale)
    ts, cat_of = text_scorer()
    for objs in gt.values():
        for o in objs:
            if o["label"] in ("crack", "hotspot"):
                o["category"] = cat_of.get(o["reason"])
    r = evaluate(gt, sub, text_score=ts)
    pc = r["per_class"]
    line = (f"{a.split}{a.fold} {a.tag or '':10s} {a.variant:7s} 總分 {r['score']:.4f}｜TIoU {r['F1_TIoU']:.4f}"
            f"（panel {pc['solar_panel']['F1']:.3f}、crack {pc['crack']['F1']:.3f}[{pc['crack']['n_gt']}/{pc['crack']['n_pred']}]"
            f"、hotspot {pc['hotspot']['F1']:.3f}[{pc['hotspot']['n_gt']}/{pc['hotspot']['n_pred']}]）"
            f"｜TEXT {r['F1_TEXT']:.3f}（raw {r['raw']:.3f}，{ {k: round(v, 2) for k, v in r['m_k'].items()} }）")
    print(line)
    return r


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("make"); m.add_argument("--fold", type=int, required=True)
    m.add_argument("--split", choices=["official", "scene"], default="official")
    s = sp.add_parser("score"); s.add_argument("--fold", type=int, required=True)
    s.add_argument("--split", choices=["official", "scene"], default="official")
    s.add_argument("--tag", default="", help="預測存在 <版本>/<tag>/ 底下（同一組驗證影像比較多個權重）")
    s.add_argument("--variant", default="orig", choices=["orig", "palette", "zoom", "palnorm", "palette2"])
    s.add_argument("--panel-conf", type=float, default=0.5)
    s.add_argument("--anom-conf", type=float, default=0.25)
    s.add_argument("--max-crack-scale", type=float, default=2.5)
    a = ap.parse_args()
    pvvlm.repro.pin_runtime()
    make(a) if a.cmd == "make" else score(a)


if __name__ == "__main__":
    main()
