"""產生本機的資料集瀏覽頁：訓練集標註、熱點／裂痕小圖牆、測試集上的預測。

    .venv-repro/bin/python scripts/build_viewer.py                       # 預測疊 S052
    .venv-repro/bin/python scripts/build_viewer.py --sub submissions/s057.json
    open cache/viewer/index.html

- 只讀本機的 `data/`，影像不複製、也不上傳（網頁用相對路徑 `../../data/...` 直接開）
- 輸出 `cache/viewer/`：`index.html`（`scripts/viewer/index.html` 的複本）、`data.js`（標註）、`crops/`（小圖）
- 成因群取自 `cache/text/reason_groups.json`（`scripts/reason_groups.py`）；場景分組取自官方 `train_groups.csv`
"""
# ⚠️ 必須早於 numpy / torch / cv2（RESULTS.md §14.26）
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse
import json
import os
import random
import shutil
import sys

import cv2
import numpy as np

OUT = os.path.join("cache", "viewer")
LABELS = ["solar_panel", "crack", "hotspot"]


def crop(img, pts, size=120, pad=0.18):
    q = np.asarray(pts, np.float32)
    x0, y0 = q.min(0)
    x1, y1 = q.max(0)
    w, h = x1 - x0, y1 - y0
    x0, y0 = int(max(0, x0 - pad * w)), int(max(0, y0 - pad * h))
    x1, y1 = int(min(img.shape[1], x1 + pad * w)), int(min(img.shape[0], y1 + pad * h))
    c = img[y0:y1, x0:x1]
    if c.size == 0:
        return None
    s = size / max(c.shape[:2])
    return cv2.resize(c, (max(1, int(c.shape[1] * s)), max(1, int(c.shape[0] * s))), interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default="submissions/s052.json", help="疊在測試集上的提交檔")
    ap.add_argument("--normal", type=int, default=300, help="小圖牆的正常 IR 模組（對照組）數量")
    a = ap.parse_args()
    sys.path.insert(0, "src")
    from pvvlm.dataset import image_path, list_indices, load_split
    from pvvlm.scene import official_groups

    os.makedirs(os.path.join(OUT, "crops"), exist_ok=True)
    rg = json.load(open(os.path.join("cache", "text", "reason_groups.json"), encoding="utf-8"))["groups"]
    group_of = {}
    for g, sents in rg.items():
        for t, n in sents.items():
            if t not in group_of or n > group_of[t][1]:
                group_of[t] = (g, n)
    reasons, rid = [], {}

    def reason_index(t):
        if not t:
            return -1
        if t not in rid:
            rid[t] = len(reasons)
            reasons.append([t, group_of.get(t, ("?", 0))[0]])
        return rid[t]

    root = "data/train_set"
    idx = list_indices(root)
    S = load_split(root, idx)
    grp = official_groups()
    rng = random.Random(0)
    train, crops, normals = [], [], []
    for n, i in enumerate(idx):
        item = {"id": i, "g": grp.get(i, "?")}
        for m in ("EO", "IR"):
            p = str(image_path(root, i, m))
            img = cv2.imread(p)
            shapes = S[(i, m)].shapes
            item[m] = {"src": "../../" + p, "w": img.shape[1], "h": img.shape[0],
                       "s": [[LABELS.index(s.label), np.round(np.asarray(s.points)).astype(int).tolist(), reason_index(s.reason)]
                             for s in shapes]}
            for j, s in enumerate(shapes):
                if s.label != "solar_panel":
                    c = crop(img, s.points)
                    if c is not None:
                        f = f"crops/tr_{i}_{m}_{j}.jpg"
                        cv2.imwrite(os.path.join(OUT, f), c, [cv2.IMWRITE_JPEG_QUALITY, 85])
                        crops.append({"set": "train", "lab": s.label, "f": f, "id": i, "g": item["g"],
                                      "r": reason_index(s.reason)})
                elif m == "IR":
                    normals.append((i, j, p, s.points, item["g"]))
        train.append(item)
        if n % 200 == 0:
            print(f"訓練集 {n}/{len(idx)}", flush=True)
    for i, j, p, pts, g in rng.sample(normals, min(a.normal, len(normals))):
        c = crop(cv2.imread(p), pts)
        if c is not None:
            f = f"crops/nm_{i}_{j}.jpg"
            cv2.imwrite(os.path.join(OUT, f), c, [cv2.IMWRITE_JPEG_QUALITY, 85])
            crops.append({"set": "normal", "lab": "solar_panel", "f": f, "id": i, "g": g, "r": -1})

    # 測試集：原始影像（假色就是假色）＋提交檔的預測
    sub = json.load(open(a.sub, encoding="utf-8"))
    conv = set(json.load(open("data/test_set_norm/normalize_manifest.json"))["converted"])
    test = {}
    for k, objs in sub.items():
        m = "EO" if "/EO/" in k else "IR"
        stem = os.path.basename(k)[:-4]
        p = os.path.join("data", "test_set", m, "image", os.path.basename(k))
        img = cv2.imread(p)
        t = test.setdefault(stem, {"id": stem, "fc": False})
        if m == "IR":
            t["fc"] = os.path.basename(k) in conv
        t[m] = {"src": "../../" + p, "w": img.shape[1], "h": img.shape[0],
                "s": [[LABELS.index(o["label"]), np.round(np.asarray(o["points"])).astype(int).tolist(),
                       reason_index(o.get("reason"))] for o in objs]}
        for j, o in enumerate(objs):
            if o["label"] == "hotspot":
                c = crop(img, o["points"])
                if c is not None:
                    f = f"crops/te_{stem}_{j}.jpg"
                    cv2.imwrite(os.path.join(OUT, f), c, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    crops.append({"set": "test", "lab": "hotspot", "f": f, "id": stem,
                                  "g": "假色" if os.path.basename(k) in conv else "灰階", "r": reason_index(o.get("reason"))})
    data = {"train": train, "test": sorted(test.values(), key=lambda t: t["id"]), "crops": crops,
            "reasons": reasons, "sub": os.path.basename(a.sub)}
    with open(os.path.join(OUT, "data.js"), "w", encoding="utf-8") as f:
        f.write("window.DATA=" + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n")
    shutil.copy(os.path.join("scripts", "viewer", "index.html"), os.path.join(OUT, "index.html"))
    print(f"訓練 {len(train)} 對、測試 {len(test)} 對、小圖 {len(crops)} 張 → {OUT}/index.html")


if __name__ == "__main__":
    main()
