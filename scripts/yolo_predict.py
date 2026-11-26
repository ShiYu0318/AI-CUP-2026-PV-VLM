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


def cross2(a, b):
    """二維外積（NumPy 2 的 np.cross 不收 2 維向量）。"""
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def to_quad_linefit(poly, trim=0.15):
    """DP 四邊形只用來把凸包上的點分到四條邊；每條邊去掉靠角的 trim 比例後擬合直線，角點＝相鄰直線交點。

    遮罩的角是圓的，DP 頂點落在圓角內側、把角切掉；直線交點把真正的角補回來（RESULTS.md §15.65）。
    交點離 DP 頂點超過該邊長的 25% 就退回 DP 頂點。
    """
    quad = to_quad(poly)
    if quad is None:
        return None
    quad = np.asarray(quad, np.float64)
    pts = cv2.convexHull(np.asarray(poly, np.float32)).reshape(-1, 2).astype(np.float64)
    # 把凸包加密，讓每條邊都有足夠的點
    dense = []
    for a, b in zip(pts, np.roll(pts, -1, 0)):
        n = max(2, int(np.ceil(np.linalg.norm(b - a))))
        dense.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    dense = np.concatenate(dense)
    lines = []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        d = b - a
        L = np.linalg.norm(d)
        if L < 1e-6:
            return quad
        t = (dense - a) @ d / L ** 2
        dist = np.abs(cross2(d, dense - a)) / L
        m = (t > trim) & (t < 1 - trim) & (dist < 0.1 * L + 2)
        if m.sum() < 2:
            return quad
        vx, vy, x0, y0 = cv2.fitLine(dense[m].astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))
    out = []
    for i in range(4):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]  # 頂點 i 是邊 i−1 與邊 i 的交點
        den = cross2(d1, d2)
        if abs(den) < 1e-6:
            return quad
        x = p1 + d1 * cross2(p2 - p1, d2) / den
        side = min(np.linalg.norm(quad[i] - quad[i - 1]), np.linalg.norm(quad[(i + 1) % 4] - quad[i]))
        if np.linalg.norm(x - quad[i]) > 0.25 * side:
            return quad
        out.append(x)
    return np.asarray(out)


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


SHAPES = {"quad": to_quad, "linefit": to_quad_linefit, "poly": to_poly}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True, help="glob")
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=768)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--shape", choices=["quad", "linefit", "poly"], default="quad")
    ap.add_argument("--adaptive", default=None,
                    help="第一輪的預測檔：依每張影像的模組大小決定放大倍率（RESULTS.md §15.28）")
    ap.add_argument("--target-eo", type=float, default=127.0, help="訓練集 EO 模組中位邊長（768 輸入上）")
    ap.add_argument("--target-ir", type=float, default=184.0, help="訓練集 IR 模組中位邊長（768 輸入上）")
    ap.add_argument("--max-imgsz", type=int, default=3072)
    ap.add_argument("--device", default="mps", help="mps（預設）或 cpu——GPU 正在訓練時改用 cpu（§15.21）")
    ap.add_argument("--batch", type=int, default=16, help="imgsz 時的批次大小（放大時依面積縮小）；大模型在 16GB GPU 上用 4")
    a = ap.parse_args()
    files = sorted(glob.glob(a.images))
    model = YOLO(a.weights)
    out = {}
    # 每張影像的推論尺寸：預設全部 a.imgsz；--adaptive 時依第一輪的模組大小放大，
    # 讓模組回到訓練時的大小（縮小 0.4 倍的驗證集：異常 F 0 → .94 / .91，§15.28）
    size_of = {f: a.imgsz for f in files}
    if a.adaptive:
        first = json.load(open(a.adaptive))
        bins = list(range(a.imgsz, a.max_imgsz + 1, 384))
        for f in files:
            dets = [d for d in first[os.path.abspath(f)] if d["c"] >= 0.5]
            if not dets:
                continue
            w = cv2.imread(f, cv2.IMREAD_UNCHANGED).shape[1]
            side = np.median([np.sqrt(cv2.contourArea(np.asarray(d["q"], np.float32))) for d in dets]) * a.imgsz / w
            target = a.target_ir if "/IR/" in f else a.target_eo
            want = a.imgsz * min(4.0, max(1.0, target / max(side, 1e-6)))
            size_of[f] = min(bins, key=lambda b: abs(b - want))
        from collections import Counter
        print("推論尺寸分布：", dict(sorted(Counter(size_of.values()).items())), flush=True)
    jobs = []
    for sz in sorted(set(size_of.values())):
        group = [f for f in files if size_of[f] == sz]
        bs = max(1, int(a.batch * (a.imgsz / sz) ** 2))
        jobs += [(group[i:i + bs], sz) for i in range(0, len(group), bs)]
    done = 0
    for batch, sz in jobs:
        for f, r in zip(batch, model.predict(batch, imgsz=sz, conf=a.conf, device=a.device,
                                             max_det=500, retina_masks=True, verbose=False)):
            dets = []
            if r.masks is not None:
                for poly, c, k in zip(r.masks.xy, r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                    q = SHAPES[a.shape](poly)
                    if q is not None:
                        dets.append({"q": np.round(q, 2).tolist(), "c": round(float(c), 4), "k": int(k)})
            out[os.path.abspath(f)] = dets
        done += len(batch)
        print(f"{done}/{len(files)}", flush=True)
    # ⚠️ MPS 在與訓練同時跑時會**靜默地**回傳 0 個框（RESULTS.md §15.21：300/1392 張）。
    #    這個資料集每張影像都有模組，空結果一定是出錯 → 單張重跑；還是空就中止。
    empty = [f for f in files if not out[os.path.abspath(f)]]
    if empty:
        print(f"⚠️ {len(empty)} 張影像 0 個框，逐張重跑……", flush=True)
        for f in empty:
            r = model.predict([f], imgsz=size_of[f], conf=a.conf, device=a.device, max_det=500,
                              retina_masks=True, verbose=False)[0]
            dets = []
            if r.masks is not None:
                for poly, c, k in zip(r.masks.xy, r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                    q = SHAPES[a.shape](poly)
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
