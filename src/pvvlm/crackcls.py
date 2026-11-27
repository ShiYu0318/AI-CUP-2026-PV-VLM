"""第二階段裂痕分類器：EO 模組小圖 → 裂痕機率（RESULTS.md §15.96）。

模型在 Kaggle 訓練（`kaggle/pv_train.ipynb` 的 `cls_crack`）：DINOv2-Base 全微調、全部訓練資料、
輸入＝模組透視校正成 224×350 直式（四周外擴 4%）、ImageNet 正規化；頭＝[CLS ‖ patch 平均] → LayerNorm → Linear(2)。
官方 4 折：G04 AUC .997、G07 1.0；G01 那一折 .16（沒看過 G01 型），全資料模型已含 G01。

    probs = crack_probs(sub, keys, rgb_of, weights)   # {影像 key: [每片模組的裂痕機率]}，只算 EO

依「權重雜湊＋模組座標」快取在 cache/crackcls/，同一份輸入不重算。
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

W, H = 224, 350
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def _order(p):
    import cv2

    p = np.asarray(p, np.float32)
    if len(p) != 4:
        p = cv2.boxPoints(cv2.minAreaRect(p))
    c = p.mean(0)
    p = p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))]
    return np.roll(p, -int(np.argmin(p[:, 0] + p[:, 1])), 0)


def rectify(img, pts, margin=0.04):
    """模組透視校正成 224×350 直式小圖（與訓練時的驗證前處理相同）。"""
    import cv2

    q = _order(pts)
    c = q.mean(0)
    q = c + (q - c) * (1 + margin)
    land = np.linalg.norm(q[1] - q[0]) > np.linalg.norm(q[3] - q[0])
    dst = np.float32([[0, 0], [H, 0], [H, W], [0, W]]) if land else np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    out = cv2.warpPerspective(img, cv2.getPerspectiveTransform(q.astype(np.float32), dst),
                              (H, W) if land else (W, H), flags=cv2.INTER_LINEAR)
    return np.ascontiguousarray(np.rot90(out) if land else out)


def _net(backbone):
    import torch
    from transformers import AutoModel

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bb = AutoModel.from_pretrained(backbone)
            d = self.bb.config.hidden_size
            self.head = torch.nn.Sequential(torch.nn.LayerNorm(2 * d), torch.nn.Dropout(0.2), torch.nn.Linear(2 * d, 2))

        def forward(self, x):
            h = self.bb(pixel_values=x).last_hidden_state
            return self.head(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1))

    return Net()


def _load(net, sd):
    """載入權重；新舊 transformers 的 DINOv2 注意力層參數名稱不同（5.24 的 q_proj／k_proj／v_proj／o_proj
    ＝ 5.0 的 attention.query／key／value、output.dense），依模型這邊的名稱對應。"""
    want = set(net.state_dict())
    ren = {".attention.q_proj.": ".attention.attention.query.", ".attention.k_proj.": ".attention.attention.key.",
           ".attention.v_proj.": ".attention.attention.value.", ".attention.o_proj.": ".attention.output.dense."}
    out = {}
    for k, v in sd.items():
        if k not in want:
            for a, b in list(ren.items()) + [(b, a) for a, b in ren.items()]:
                if a in k and k.replace(a, b) in want:
                    k = k.replace(a, b)
                    break
        out[k] = v.float()
    net.load_state_dict(out)


def _poly_key(pts):
    return hashlib.sha1(json.dumps(np.round(np.asarray(pts, float), 2).tolist()).encode()).hexdigest()[:16]


def crack_probs(sub, keys, rgb_of, weights, backbone="facebook/dinov2-base", cache_dir="cache/crackcls"):
    """回傳 {EO 影像 key: [sub[key] 每個物件的裂痕機率]}。rgb_of(key) → 原始 BGR 影像。"""
    import torch

    tag = hashlib.sha256(open(weights, "rb").read()).hexdigest()[:12]
    os.makedirs(cache_dir, exist_ok=True)
    cpath = os.path.join(cache_dir, f"{tag}.json")
    cache = json.load(open(cpath)) if os.path.exists(cpath) else {}
    todo = [k for k in keys if "/EO/" in k and any(_poly_key(o["points"]) not in cache.get(k, {}) for o in sub[k])]
    if todo:
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        net = _net(backbone)
        sd = torch.load(weights, map_location="cpu")
        _load(net, sd)
        net.to(dev).eval()
        with torch.no_grad():
            for i, k in enumerate(todo):
                img = rgb_of(k)
                objs = sub[k]
                xs = [((rectify(img, o["points"])[..., ::-1] / 255.0 - MEAN) / STD).transpose(2, 0, 1) for o in objs]
                ps = []
                for j in range(0, len(xs), 64):
                    x = torch.from_numpy(np.ascontiguousarray(np.stack(xs[j:j + 64]))).float().to(dev)
                    ps += net(x).float().softmax(1)[:, 1].cpu().tolist()
                cache.setdefault(k, {}).update({_poly_key(o["points"]): round(p, 5) for o, p in zip(objs, ps)})
                if i % 100 == 0:
                    print(f"裂痕分類器 {i}/{len(todo)} 張", flush=True)
        json.dump(cache, open(cpath, "w"))
    return {k: [cache[k][_poly_key(o["points"])] for o in sub[k]] for k in keys if "/EO/" in k}


def add_cracks(sub, probs, thr, max_modules=40):
    """機率 ≥ thr 的 solar_panel 模組改判 crack；只在模組數 ≤ max_modules 的影像（遠景不送裂痕，S027）。回傳新增片數。"""
    n = 0
    for k, ps in probs.items():
        if len(sub[k]) > max_modules:
            continue
        for o, p in zip(sub[k], ps):
            if o["label"] == "solar_panel" and p >= thr:
                o["label"] = "crack"
                n += 1
    return n
