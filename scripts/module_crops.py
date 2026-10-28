"""兩階段管線的第二階段資料：每片模組透視校正成 224×224 小圖，給 YOLO26-cls 訓練「正常／異常」（RESULTS.md §15.61）。

    # 驗證用：官方分組第 1 折（G02 等遠景）當驗證——**選模型一律用官方分組**
    .venv-repro/bin/python scripts/module_crops.py --modality IR --split official --val-fold 1
    # 最終模型：全部訓練影像
    .venv-repro/bin/python scripts/module_crops.py --modality IR --val-fold -1

⚠️ 細分場景折（`--split scene`）有同地點連拍洩漏：DINOv2 分類器在 sc0 上 F1 1.000，官方分組 of1（遠景）只有 .351，
   而 LB 熱點 .388——官方分組才預測得到 LB（RESULTS.md §15.61）。

輸出 `cache/modcls/<IR|EO>_<of|sc><折>/`：Ultralytics 分類格式 `train/<類別>/*.jpg`、`val/<類別>/*.jpg`，
另外 `val_meta.json`（每張驗證小圖的影像、模組序號、標籤、是否為假色模擬）給 `scripts/module_cls.py` 算模組 F1。

小圖的內容
----------
- IR：三個通道各放一種資訊，讓只看一片模組的分類器也能「和同圖其他模組比」（熱點的定義）：
  ch0 原始亮度；ch1 亮度 − 同圖各模組平均亮度的中位數 + 128；ch2 (亮度 − 這片模組的平均) × 2 + 128（局部亮點）
- EO：原始彩色（裂痕要看紋理與顏色）
- IR 另加假色模擬（`synth_anomaly.palette_testlike`：亮度上推、最亮處飽和、假色色盤、JPEG、反查回灰階），
  讓分類器看過測試集那種影像——Public 的熱點幾乎都在假色影像上

類別平衡：異常全收；正常收「同圖有異常的模組」每張最多 `--hard-per-image` 片（最難分的負樣本）＋其他影像隨機補到異常數的 `--neg-ratio` 倍。
驗證集收驗證折的**全部**模組（真實分布），F1 才有意義。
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

SIZE = 224
ANOM = {"IR": "hotspot", "EO": "crack"}


def warp(img, quad, size=SIZE):
    from pvvlm.dino import order_quad

    dst = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], np.float32)
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(order_quad(quad), dst), (size, size),
                               flags=cv2.INTER_LINEAR)


def module_means(gray, quads):
    out = []
    for q in quads:
        mk = np.zeros(gray.shape, np.uint8)
        cv2.fillPoly(mk, [np.round(np.asarray(q)).astype(np.int32)], 1)
        v = gray[mk > 0]
        out.append(float(v.mean()) if v.size else 0.0)
    return out


def crops(img_bgr, quads, modality):
    """一張影像的所有模組 → 小圖（BGR uint8）。IR 依上面的三通道定義；EO 原始彩色。"""
    if modality == "EO":
        return [warp(img_bgr, q) for q in quads]
    gray = img_bgr if img_bgr.ndim == 2 else cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    means = module_means(gray, quads)
    med = float(np.median(means)) if means else 0.0
    out = []
    for q, mu in zip(quads, means):
        g = warp(gray, q).astype(np.float32)
        c1 = np.clip(g - med + 128, 0, 255)
        c2 = np.clip((g - mu) * 2 + 128, 0, 255)
        out.append(np.dstack([g, c1, c2]).astype(np.uint8))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", choices=["IR", "EO"], required=True)
    ap.add_argument("--split", choices=["official", "scene"], default="official")
    ap.add_argument("--val-fold", type=int, default=1, help="第幾折（0～3）當驗證；-1 = 全部拿來訓練")
    ap.add_argument("--neg-ratio", type=float, default=8.0)
    ap.add_argument("--palette", type=int, default=1, help="IR 每張訓練影像另加幾份假色模擬")
    ap.add_argument("--hard-per-image", type=int, default=10, help="有異常的影像每份最多收幾片正常模組")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    sys.path.insert(0, "src")
    sys.path.insert(0, "scripts")
    from synth_anomaly import palette_testlike

    from pvvlm.dataset import image_path, list_indices, load_split
    from pvvlm.scene import cv_splits, official_cv_splits

    root = "data/train_set"
    idx = list_indices(root)
    if a.val_fold >= 0:
        tr, va = (official_cv_splits(idx) if a.split == "official" else cv_splits(root, idx, k=4))[a.val_fold]
    else:
        tr, va = idx, []
    m, anom = a.modality, ANOM[a.modality]
    tag = ("of" if a.split == "official" else "sc") + str(a.val_fold) if a.val_fold >= 0 else "all"
    out = os.path.join("cache", "modcls", f"{m}_{tag}")
    shutil.rmtree(out, ignore_errors=True)
    rng, nrng = random.Random(a.seed), np.random.default_rng(a.seed)
    S = load_split(root, idx, modality=m)
    pool, meta, n = [], [], {"train_anom": 0, "train_normal": 0, "val": 0}

    def save(split, cls, name, im):
        d = os.path.join(out, split, cls)
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, name), im, [cv2.IMWRITE_JPEG_QUALITY, 95])

    for i in sorted(set(tr) | set(va)):
        sh = [s for s in S[(i, m)].shapes if s.label in ("solar_panel", anom)]
        if not sh:
            continue
        img = cv2.imread(str(image_path(root, i, m)))
        quads = [s.points for s in sh]
        lab = [s.label == anom for s in sh]
        versions = [("o", img)]
        if m == "IR" and (i in va or any(lab)):
            versions += [(f"p{v}", palette_testlike(img, nrng)) for v in range(a.palette)]
        hard = set(rng.sample([j for j, y in enumerate(lab) if not y], min(a.hard_per_image, lab.count(False))))
        for tag, im in versions:
            cs = crops(im, quads, m)
            for j, (c, y) in enumerate(zip(cs, lab)):
                name = f"{i}_{j}_{tag}.jpg"
                if i in va:
                    save("val", anom if y else "normal", name, c)
                    meta.append({"f": name, "id": i, "j": j, "y": int(y), "palette": tag != "o"})
                    n["val"] += 1
                elif y or (any(lab) and j in hard):  # 異常＋同圖部分正常（最難分的負樣本）
                    save("train", anom if y else "normal", name, c)
                    n["train_anom" if y else "train_normal"] += 1
                elif tag == "o" and not any(lab):
                    pool.append((name, c))
    rng.shuffle(pool)
    extra = max(0, int(a.neg_ratio * n["train_anom"]) - n["train_normal"])
    for name, c in pool[:extra]:
        save("train", "normal", name, c)
        n["train_normal"] += 1
    if not va:  # Ultralytics 需要 val 資料夾：全資料模式放少量訓練樣本只為了跑得起來
        for cls in ("normal", anom):
            src = os.path.join(out, "train", cls)
            os.makedirs(os.path.join(out, "val", cls), exist_ok=True)
            for f in sorted(os.listdir(src))[:20]:
                shutil.copy(os.path.join(src, f), os.path.join(out, "val", cls, f))
    json.dump(meta, open(os.path.join(out, "val_meta.json"), "w"))
    print(f"{out}：{n}")


if __name__ == "__main__":
    main()
