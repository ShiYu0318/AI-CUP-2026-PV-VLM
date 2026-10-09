"""用訓練好的 YOLO-seg 對一批影像推論，輸出四邊形＋信心分數的 JSON。

    .venv-yolo/bin/python scripts/yolo_predict.py --weights cache/yolo_runs/fold0_n768/weights/best.pt \\
        --images 'data/train_set/train/*/image/*.jpg' --out cache/yolo_pred/fold0_n768_train.json

輸出 `{影像絕對路徑: [{"q": [[x, y] × 4], "c": 信心, "k": 類別編號}, ...]}`；門檻由管線端（`PVVLM_YOLO_CONF`）決定。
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
                for poly, c, k in zip(r.masks.xy, r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                    q = to_quad(poly) if a.shape == "quad" else to_poly(poly)
                    if q is not None:
                        dets.append({"q": np.round(q, 2).tolist(), "c": round(float(c), 4), "k": int(k)})
            out[os.path.abspath(f)] = dets
        print(f"{min(s + 16, len(files))}/{len(files)}", flush=True)
    # ⚠️ MPS 在與訓練同時跑時會**靜默地**回傳 0 個框（RESULTS.md §15.21：300/1392 張）。
    #    這個資料集每張影像都有模組，空結果一定是出錯 → 單張重跑；還是空就中止。
    empty = [f for f in files if not out[os.path.abspath(f)]]
    if empty:
        print(f"⚠️ {len(empty)} 張影像 0 個框，逐張重跑……", flush=True)
        for f in empty:
            r = model.predict([f], imgsz=a.imgsz, conf=a.conf, device="mps", max_det=500,
                              retina_masks=True, verbose=False)[0]
            dets = []
            if r.masks is not None:
                for poly, c, k in zip(r.masks.xy, r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                    q = to_quad(poly) if a.shape == "quad" else to_poly(poly)
                    if q is not None:
                        dets.append({"q": np.round(q, 2).tolist(), "c": round(float(c), 4), "k": int(k)})
            out[os.path.abspath(f)] = dets
        still = [f for f in empty if not out[os.path.abspath(f)]]
        if still:
            raise SystemExit(f"❌ 重跑後仍有 {len(still)} 張 0 個框（例如 {still[:3]}）——"
                             "GPU 可能正被其他工作占用，請確認沒有同時在訓練")
        print("   重跑後全部有框 ✓", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f)
    print(f"→ {a.out}（{len(out)} 張、{sum(len(v) for v in out.values())} 個框）")


if __name__ == "__main__":
    main()
