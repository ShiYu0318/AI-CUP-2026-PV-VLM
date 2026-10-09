"""「縮小的驗證集」：模擬測試集的遠景小模組（RESULTS.md §15.27）。

    .venv-repro/bin/python scripts/zoomval.py make  --fold 0 --factor 0.4 --out cache/zoomval/f0_x0.4
    .venv-yolo/bin/python scripts/yolo_predict.py --weights W --images 'cache/zoomval/f0_x0.4/*.jpg' --out P
    .venv-repro/bin/python scripts/zoomval.py score --dir cache/zoomval/f0_x0.4 --pred P [--anom-conf 0.25]

為什麼：三類 YOLO 在 fold0 有 hotspot F .95，測試集上卻只判出 1 個熱點。目視：訓練／驗證多是近拍大模組，
測試多是遠景小模組。fold0 的分數預測不了測試集 → 需要一把會懲罰「只認得大模組」的尺。
做法：fold0 驗證影像縮成 factor 倍、貼在原尺寸黑色畫布的隨機位置（測試影像的背景本來就是黑的），GT 一起換算。
"""
# ⚠️ 必須早於 numpy / torch / cv2（RESULTS.md §14.26）
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse
import json
import os

import cv2
import numpy as np


def make(a):
    from pvvlm.dataset import image_path, list_indices, load_split
    from pvvlm.scene import cv_splits

    root = "data/train_set"
    idx = list_indices(root)
    _, va = cv_splits(root, idx, k=4)[a.fold]
    rng = np.random.default_rng(0)
    os.makedirs(a.out, exist_ok=True)
    gt = {}
    for m in ("EO", "IR"):
        S = load_split(root, va, modality=m)
        for i in va:
            im = cv2.imread(str(image_path(root, i, m)))
            h, w = im.shape[:2]
            sm = cv2.resize(im, (max(1, int(w * a.factor)), max(1, int(h * a.factor))), interpolation=cv2.INTER_AREA)
            ox, oy = int(rng.integers(0, w - sm.shape[1] + 1)), int(rng.integers(0, h - sm.shape[0] + 1))
            canvas = np.zeros_like(im)
            canvas[oy:oy + sm.shape[0], ox:ox + sm.shape[1]] = sm
            p = os.path.abspath(f"{a.out}/{m}_{i}.jpg")
            cv2.imwrite(p, canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])
            gt[p] = [{"label": s.label, "points": (np.array(s.points) * a.factor + [ox, oy]).tolist()}
                     for s in S[(i, m)].shapes]
    json.dump(gt, open(f"{a.out}/gt.json", "w"))
    print(f"{len(gt)} 張 → {a.out}")


def score(a):
    from pvvlm.scoring import PROTOCOL_FAMILY, Prediction, evaluate

    labels = {0: "solar_panel", 1: "crack", 2: "hotspot"}
    gt = json.load(open(f"{a.dir}/gt.json"))
    pred = json.load(open(a.pred))
    G = {k: [Prediction(g["label"], g["points"]) for g in v] for k, v in gt.items()}
    P = {}
    for k in G:
        dets = [d for d in pred[k] if d["c"] >= (a.anom_conf if d.get("k", 0) else a.conf)]
        anom = [d for d in dets if d.get("k", 0)]
        if anom:
            from pvvlm.geometry import iou
            dets = [d for d in dets if d.get("k", 0) or max(iou(d["q"], x["q"]) for x in anom) <= 0.5]
        P[k] = [Prediction(labels[d.get("k", 0)], d["q"]) for d in dets]
    r = evaluate(G, P, PROTOCOL_FAMILY[0])
    out = []
    for c in ("crack", "hotspot", "solar_panel"):
        v = r["per_class"][c]
        R, Pp = v["recall"], v["precision"]
        out.append(f"{c} R {R:.3f} P {Pp:.3f} F {2 * R * Pp / (R + Pp) if R + Pp else 0:.3f}")
    print(f"TIoU macro {r['F1_TIoU']:.4f}｜" + "｜".join(out))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("make"); m.add_argument("--fold", type=int, default=0)
    m.add_argument("--factor", type=float, default=0.4); m.add_argument("--out", required=True)
    s = sp.add_parser("score"); s.add_argument("--dir", required=True); s.add_argument("--pred", required=True)
    s.add_argument("--conf", type=float, default=0.5); s.add_argument("--anom-conf", type=float, default=0.25)
    a = ap.parse_args()
    make(a) if a.cmd == "make" else score(a)


if __name__ == "__main__":
    main()
