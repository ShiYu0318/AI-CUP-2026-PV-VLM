"""產生 VLM 零樣本評審用的模組鄰域裁切圖（RESULTS.md §15.98、kaggle/vlm_judge.ipynb）。

    .venv-repro/bin/python scripts/vlm_crops.py --sub s096 --out cache/kaggle/pv-vlm-crops

每張圖＝候選模組外擴一片模組寬度的鄰域（3×3）、放大到寬約 384 px、中間那片畫綠框。
- test：該提交每張假色 IR 的候選＝去樣板分數前 25 名 ∪ 目前已判熱點 ∪ 場地分類器 ≥ .5（只推論，不訓練——N15）
- train：訓練 IR（灰階 → 每張自動拉伸 → inferno 假色，與測試的假色同一型）的 GT 模組：
  全部熱點（正）＋每張圖去樣板最高的 5 片非熱點（困難負）＋隨機 2 片；零熱點群組抽 150 張同樣取 7 片 → 量 AUC 與跨群組誤報
輸出 crops/*.jpg ＋ index.json：{id: {"set", "key", "idx", "label"（train 才有）, "group"（train）, "tmpl"}}
"""
import argparse
import csv
import glob
import json
import os
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from pvvlm.modules import template_scores  # noqa: E402
from pvvlm.palette import palettes  # noqa: E402


def crop(bgr, pts, width=384):
    q = np.asarray(pts, np.float32)
    x0, y0 = q.min(0)
    x1, y1 = q.max(0)
    mw, mh = x1 - x0, y1 - y0
    H, W = bgr.shape[:2]
    a0, b0 = int(max(0, x0 - mw)), int(max(0, y0 - mh))
    a1, b1 = int(min(W, x1 + mw)), int(min(H, y1 + mh))
    c = bgr[b0:b1, a0:a1].copy()
    s = width / max(c.shape[1], 1)
    c = cv2.resize(c, (width, max(1, int(round(c.shape[0] * s)))), interpolation=cv2.INTER_CUBIC)
    cv2.polylines(c, [np.round((q - [a0, b0]) * s).astype(np.int32)], True, (0, 255, 0), 2)
    return c


def to_false_color(gray):
    fg = gray > 12
    v = gray[fg].astype(np.float32)
    lo, hi = (np.percentile(v, 1), np.percentile(v, 99.5)) if v.size else (0, 255)
    g8 = np.clip((gray.astype(np.float32) - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
    out = palettes()["inferno"][g8][..., ::-1].astype(np.uint8)
    out[~fg] = 0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default="s096")
    ap.add_argument("--out", default="cache/kaggle/pv-vlm-crops")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--site", default="cache/weights/site_cls_v1.pt", help="場地分類器權重；空字串＝不加")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    root = os.path.join(a.out, "vlmdata")
    if os.path.exists(a.out):
        shutil.rmtree(a.out)
    os.makedirs(os.path.join(root, "crops"))
    index = {}

    def put(cid, img, meta):
        cv2.imwrite(os.path.join(root, "crops", f"{cid}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        index[cid] = meta

    # 測試集候選
    sub = json.load(open(f"submissions/{a.sub}.json"))
    conv = set(json.load(open("data/test_set_lum/normalize_manifest.json"))["converted"])
    for k in sorted(sub):
        if "/IR/" not in k or os.path.basename(k) not in conv:
            continue
        bgr = cv2.imread("data/test_set/" + k.split("test/", 1)[1])
        objs = sub[k]
        t = template_scores(bgr, [o["points"] for o in objs])
        cand = set(np.argsort(-t)[:a.top].tolist()) | {j for j, o in enumerate(objs) if o["label"] == "hotspot"}
        if a.site:  # 場地分類器 ≥ .5 的也要（S100 的加判候選）
            from pvvlm.sitecls import site_scores

            ss = site_scores(bgr, [o["points"] for o in objs], a.site)
            cand |= {j for j in range(len(objs)) if ss[j] >= 0.5}
        for j in sorted(cand):
            put(f"te_{os.path.basename(k)[:-4]}_{j}", crop(bgr, objs[j]["points"]),
                {"set": "test", "key": k, "idx": j, "tmpl": round(float(t[j]), 2), "picked": objs[j]["label"] == "hotspot"})
    # 訓練集驗證
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open("data/SolarDefectDataset_supplement/train_groups.csv"))}
    files = sorted(glob.glob("data/train_set/train/IR/label/*.json"))
    hot_ids, zero_ids = [], []
    for p in files:
        i = os.path.basename(p)[:-5]
        sh = json.load(open(p, encoding="utf-8"))["shapes"]
        (hot_ids if any(s["label"] == "hotspot" for s in sh) else zero_ids).append(i)
    hot_groups = {grp[i] for i in hot_ids}
    zero_pool = [i for i in zero_ids if grp[i] not in hot_groups]
    pick_zero = list(rng.choice(zero_pool, min(150, len(zero_pool)), replace=False))
    for i in hot_ids + pick_zero:
        sh = [s for s in json.load(open(f"data/train_set/train/IR/label/{i}.json", encoding="utf-8"))["shapes"]
              if len(s["points"]) >= 3]
        if len(sh) < 2:
            continue
        bgr = to_false_color(cv2.imread(f"data/train_set/train/IR/image/{i}.jpg", cv2.IMREAD_GRAYSCALE))
        t = template_scores(bgr, [s["points"] for s in sh])
        pos = [j for j, s in enumerate(sh) if s["label"] == "hotspot"]
        neg = [j for j in np.argsort(-t) if j not in pos][:5]
        rest = [j for j in range(len(sh)) if j not in pos and j not in neg]
        neg += list(rng.choice(rest, min(2, len(rest)), replace=False)) if rest else []
        for j in pos + [int(x) for x in neg]:
            put(f"tr_{i}_{j}", crop(bgr, sh[j]["points"]),
                {"set": "train", "key": i, "idx": int(j), "label": int(j in pos), "group": grp[i], "tmpl": round(float(t[j]), 2)})
    json.dump(index, open(os.path.join(root, "index.json"), "w"), ensure_ascii=False)
    n_te = sum(v["set"] == "test" for v in index.values())
    n_tr = sum(v["set"] == "train" for v in index.values())
    n_pos = sum(v.get("label", 0) for v in index.values())
    print(f"測試候選 {n_te} 張、訓練驗證 {n_tr} 張（熱點 {n_pos}）")
    z = shutil.make_archive(a.out, "zip", a.out)
    print(f"→ {z}（{os.path.getsize(z) / 2**20:.0f} MB）")


if __name__ == "__main__":
    main()
