"""用訓練好的 YOLO-seg 對一批影像推論，輸出四邊形＋信心分數的 JSON。

    .venv-yolo/bin/python scripts/yolo_predict.py --weights cache/yolo_runs/fold0_n768/weights/best.pt \\
        --images 'data/train_set/train/*/image/*.jpg' --out cache/yolo_pred/fold0_n768_train.json

輸出 `{影像絕對路徑: [{"q": [[x, y] × 4], "c": 信心}, ...]}`；門檻由管線端（`PVVLM_YOLO_CONF`）決定。
遮罩輪廓 → approxPolyDP 逐步放寬到 4 個頂點；做不到就用 minAreaRect。
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np
from ultralytics import YOLO


def to_quad(poly):
    poly = np.asarray(poly, np.float32)
    if len(poly) < 3:
        return None
    hull = cv2.convexHull(poly)
    peri = cv2.arcLength(hull, True)
    for eps in (0.01, 0.02, 0.03, 0.05, 0.08):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            return ap.reshape(4, 2)
    return cv2.boxPoints(cv2.minAreaRect(hull))


def to_poly(poly, eps=0.004, max_pts=100):
    """凸包＋輕度簡化的多邊形（官方允許 3～100 點）。"""
    poly = np.asarray(poly, np.float32)
    if len(poly) < 3:
        return None
    hull = cv2.convexHull(poly)
    peri = cv2.arcLength(hull, True)
    ap = cv2.approxPolyDP(hull, eps * peri, True).reshape(-1, 2)
    while len(ap) > max_pts:
        eps *= 1.5
        ap = cv2.approxPolyDP(hull, eps * peri, True).reshape(-1, 2)
    return ap if len(ap) >= 3 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True, help="glob")
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=768)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--shape", choices=["quad", "poly"], default="quad")
    a = ap.parse_args()
    files = sorted(glob.glob(a.images))
    model = YOLO(a.weights)
    out = {}
    for s in range(0, len(files), 16):
        batch = files[s:s + 16]
        for f, r in zip(batch, model.predict(batch, imgsz=a.imgsz, conf=a.conf, device="mps",
                                             max_det=500, retina_masks=True, verbose=False)):
            dets = []
            if r.masks is not None:
                for poly, c in zip(r.masks.xy, r.boxes.conf.tolist()):
                    q = to_quad(poly) if a.shape == "quad" else to_poly(poly)
                    if q is not None:
                        dets.append({"q": np.round(q, 2).tolist(), "c": round(float(c), 4)})
            out[os.path.abspath(f)] = dets
        print(f"{min(s + 16, len(files))}/{len(files)}", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f)
    print(f"→ {a.out}（{len(out)} 張、{sum(len(v) for v in out.values())} 個框）")


if __name__ == "__main__":
    main()
