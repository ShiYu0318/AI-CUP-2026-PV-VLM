"""程序化合成異常：在正常模組上畫熱點 / 裂痕，擴充 YOLO 三類訓練集（RESULTS.md §15.27）。

    .venv-repro/bin/python scripts/synth_anomaly.py --src cache/yolo/fold0_3cls --dst cache/yolo/fold0_3cls_syn

為什麼
------
三類 YOLO 在 fold0（未見場景）有 crack .93 / hotspot 1.0 的召回，到了測試集卻只判出 1 個熱點。
目視（cache/sheet_train_hot.jpg vs sheet_test_hot.jpg）：訓練集的熱點是**少數幾片模組**反覆出現
（近乎重複影格）、多是近拍的大亮塊；測試集多是遠景小模組上的**圓形亮斑**，大小位置不固定。
模型學到的是「那幾片模組」，不是「熱點」。物理上熱點就是局部升溫 → 程序化合成是合理的。

做法（只動訓練集；驗證集維持真實異常）：
- 每張訓練影像產生 1 張合成版，從正常模組裡隨機挑 1～4 片
- IR：模組內隨機位置畫圓形或方形的高斯亮斑（半徑 6%～30% 模組邊長、亮度 +40～+150）→ hotspot
- EO：白色斑點群（3～10 點）或細白裂紋折線 → crack
- 原本的異常標註保留
"""
# ⚠️ 必須早於 numpy / torch / cv2（RESULTS.md §14.26）
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse
import os
import shutil

import cv2
import numpy as np


def read_labels(path, w, h):
    out = []
    for line in open(path):
        v = line.split()
        pts = (np.array(list(map(float, v[1:])), np.float32).reshape(-1, 2) * [w, h]).astype(np.float32)
        out.append([int(v[0]), pts])
    return out


def rand_point(poly, rng):
    x0, y0 = poly.min(0); x1, y1 = poly.max(0)
    for _ in range(50):
        p = (rng.uniform(x0, x1), rng.uniform(y0, y1))
        if cv2.pointPolygonTest(poly, p, True) > 2:
            return p
    return tuple(poly.mean(0))


def add_hotspot(img, poly, rng):
    side = np.sqrt(cv2.contourArea(poly))
    cx, cy = rand_point(poly, rng)
    r = max(1.5, side * rng.uniform(0.06, 0.30))
    amp = rng.uniform(40, 150)
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]].astype(np.float32)
    if rng.random() < 0.6:                                   # 圓形熱斑
        blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (r / 1.5) ** 2))
    else:                                                    # 方形（電池片）熱區
        blob = ((np.abs(xx - cx) < r) & (np.abs(yy - cy) < r * rng.uniform(0.5, 1.5))).astype(np.float32)
        blob = cv2.GaussianBlur(blob, (0, 0), max(0.8, r / 6))
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [poly.astype(np.int32)], 1)
    add = (amp * blob * mask)[..., None]
    return np.clip(img.astype(np.float32) + add, 0, 255).astype(np.uint8)


def add_crack(img, poly, rng):
    side = np.sqrt(cv2.contourArea(poly))
    out = img.copy()
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [poly.astype(np.int32)], 1)
    layer = np.zeros(img.shape[:2], np.float32)
    if rng.random() < 0.5:                                   # 白色斑點群
        cx, cy = rand_point(poly, rng)
        for _ in range(rng.integers(3, 11)):
            p = (int(cx + rng.normal(0, side * 0.12)), int(cy + rng.normal(0, side * 0.12)))
            cv2.circle(layer, p, max(1, int(side * rng.uniform(0.01, 0.035))), 1.0, -1)
    else:                                                    # 細白裂紋折線
        p = np.array(rand_point(poly, rng))
        pts = [p]
        ang = rng.uniform(0, np.pi)
        for _ in range(rng.integers(3, 8)):
            ang += rng.normal(0, 0.6)
            p = p + side * rng.uniform(0.05, 0.15) * np.array([np.cos(ang), np.sin(ang)])
            pts.append(p)
        cv2.polylines(layer, [np.array(pts, np.int32)], False, 1.0, max(1, int(side * 0.012)))
    layer = cv2.GaussianBlur(layer, (0, 0), 0.7) * mask
    a = rng.uniform(0.5, 0.9)
    white = rng.uniform(200, 255)
    out = (out.astype(np.float32) * (1 - a * layer[..., None]) + white * a * layer[..., None])
    return np.clip(out, 0, 255).astype(np.uint8)


def palette_roundtrip(img, rng):
    """灰階 IR → 隨機對比 → 假色色盤 → JPEG → 反查回灰階（模擬測試集 28.7% 的假色影像，§15.29）。"""
    from pvvlm.palette import palettes, to_gray

    g = img[..., 0].astype(np.float32)
    fg = g > 12
    lo = np.percentile(g[fg], rng.uniform(0, 10)) if fg.any() else 0
    hi = np.percentile(g[fg], rng.uniform(95, 100)) if fg.any() else 255
    g = np.clip((g - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
    names = sorted(palettes())
    lut = palettes()[names[int(rng.integers(len(names)))]]
    bgr = lut[g][..., ::-1].astype(np.uint8)
    bgr[~fg] = 0
    ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(85, 96))])
    gray, _, _ = to_gray(cv2.imdecode(enc, cv2.IMREAD_COLOR))
    return np.repeat(gray[..., None], 3, 2)


def palette_testlike(img, rng):
    """與測試集真實假色 IR 統計對得上的模擬（§15.46）：亮度整體往上推、最亮的部分截斷在 255。

    測試集假色反查後前景 p5 / p50 / p95 = 107 / 203 / 255、飽和（≥ 250）約 12%；
    由訓練集分位數 97 / 164 / 204 反推 ≈「亮度 × 1.43 − 32、截斷」。這裡隨機取斜率 1.4～1.9、
    目標中位 190～215，再經假色色盤、JPEG、反查回灰階。
    （舊的 `palette_roundtrip` 是往兩邊拉伸，模擬出的 p5 / p50 / p95 = 36 / 159 / 246、飽和 3.6%，與測試集不符。）
    """
    from pvvlm.palette import palettes, to_gray

    g = img[..., 0].astype(np.float32)
    fg = g > 12
    if fg.sum() < 500:
        return img
    p50 = np.percentile(g[fg], 50)
    slope, target = rng.uniform(1.4, 1.9), rng.uniform(190, 215)
    g2 = np.clip((g - p50) * slope + target, 0, 255).astype(np.uint8)
    names = sorted(palettes())
    lut = palettes()[names[int(rng.integers(len(names)))]]
    bgr = lut[g2][..., ::-1].astype(np.uint8)
    bgr[~fg] = 0
    ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(85, 96))])
    gray, _, _ = to_gray(cv2.imdecode(enc, cv2.IMREAD_COLOR))
    gray[~fg] = 0
    return np.repeat(gray[..., None], 3, 2)


def add_hotspot_v2(img, poly, rng):
    """較銳利、較亮的圓形熱斑（測試集的熱點多是遠景小模組上的圓形亮斑）。"""
    side = np.sqrt(cv2.contourArea(poly))
    cx, cy = rand_point(poly, rng)
    r = max(1.2, side * rng.uniform(0.04, 0.15))
    amp = rng.uniform(80, 180)
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]].astype(np.float32)
    blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (r / 1.5) ** 2))
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [poly.astype(np.int32)], 1)
    return np.clip(img.astype(np.float32) + (amp * blob * mask)[..., None], 0, 255).astype(np.uint8)


def add_gradient(img, poly, rng):
    """困難負樣本：大範圍、低亮度的漸層——仍是正常模組，讓模型分辨「熱斑」與「亮度不均」。"""
    side = np.sqrt(cv2.contourArea(poly))
    cx, cy = rand_point(poly, rng)
    r = side * rng.uniform(0.3, 0.7)
    amp = rng.uniform(10, 35)
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]].astype(np.float32)
    blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r ** 2))
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [poly.astype(np.int32)], 1)
    return np.clip(img.astype(np.float32) + (amp * blob * mask)[..., None], 0, 255).astype(np.uint8)


def palette_bt601(img, rng, *, return_color=False):
    """與 `palette_testlike` 相同的假色模擬，但轉回灰階改用官方 baseline 的 BT.601 亮度公式（§15.71）。

    S073 起測試集假色 IR 用 BT.601 轉灰階（S062、S073 驗證比色盤反查好），訓練影像的模擬要走同一條路。
    """
    from pvvlm.palette import palettes

    g = img[..., 0].astype(np.float32)
    fg = g > 12
    if fg.sum() < 500:
        return img
    p50 = np.percentile(g[fg], 50)
    slope, target = rng.uniform(1.4, 1.9), rng.uniform(190, 215)
    g2 = np.clip((g - p50) * slope + target, 0, 255).astype(np.uint8)
    names = sorted(palettes())
    lut = palettes()[names[int(rng.integers(len(names)))]]
    bgr = lut[g2][..., ::-1].astype(np.uint8)
    bgr[~fg] = 0
    ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(85, 96))])
    bgr = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    if return_color:
        return bgr
    bgr = bgr.astype(np.float32)
    gray = np.clip(0.114 * bgr[..., 0] + 0.587 * bgr[..., 1] + 0.299 * bgr[..., 2], 0, 255).astype(np.uint8)
    gray[~fg] = 0
    return np.repeat(gray[..., None], 3, 2)


def main_v2(a, rng):
    """第二版：只合成 IR——色盤來回（60%）＋銳利圓形熱斑＋困難負樣本漸層。"""
    src, dst = os.path.abspath(a.src), os.path.abspath(a.dst)
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst, symlinks=True)
    n = {"hot": 0, "neg": 0, "pal": 0}
    for f in sorted(os.listdir(f"{src}/images/train")):
        stem = f[:-4]
        if not stem.startswith("IR"):
            continue
        img = cv2.imread(f"{src}/images/train/{f}")
        h, w = img.shape[:2]
        labs = read_labels(f"{src}/labels/train/{stem}.txt", w, h)
        normal = [i for i, (k, _) in enumerate(labs) if k == 0 and cv2.contourArea(_) > 64]
        if len(normal) >= 2:
            pick = rng.choice(normal, size=min(len(normal), int(rng.integers(2, 6))), replace=False)
            nh = max(1, len(pick) // 2)
            for i in pick[:nh]:
                img = add_hotspot_v2(img, labs[i][1], rng); labs[i][0] = 2; n["hot"] += 1
            for i in pick[nh:]:
                img = add_gradient(img, labs[i][1], rng); n["neg"] += 1
        if rng.random() < 0.6:
            img = (palette_bt601 if a.bt601 else palette_roundtrip)(img, rng); n["pal"] += 1
        cv2.imwrite(f"{dst}/images/train/syn_{stem}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        with open(f"{dst}/labels/train/syn_{stem}.txt", "w") as fo:
            for k, pts in labs:
                xy = " ".join(f"{min(max(x / w, 0), 1):.6f} {min(max(y / h, 0), 1):.6f}" for x, y in pts)
                fo.write(f"{k} {xy}\n")
    with open(f"{dst}/data.yaml", "w") as fo:
        fo.write(open(f"{src}/data.yaml").read().replace(src, dst))
    print(f"v2 合成：熱斑 {n['hot']}、困難負樣本 {n['neg']}、色盤來回 {n['pal']} 張 → {dst}")


def main_palette(a, rng):
    """只做色盤來回：每張 IR 訓練影像多一份假色→反查的版本，標註原樣（§15.43：合成熱點斑反而有害）。"""
    src, dst = os.path.abspath(a.src), os.path.abspath(a.dst)
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst, symlinks=True)
    n = 0
    for f in sorted(os.listdir(f"{src}/images/train")):
        stem = f[:-4]
        if not stem.startswith("IR"):
            continue
        fn = palette_testlike if a.testlike else palette_roundtrip
        img = fn(cv2.imread(f"{src}/images/train/{f}"), rng)
        cv2.imwrite(f"{dst}/images/train/pal_{stem}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        shutil.copy(f"{src}/labels/train/{stem}.txt", f"{dst}/labels/train/pal_{stem}.txt")
        n += 1
    with open(f"{dst}/data.yaml", "w") as fo:
        fo.write(open(f"{src}/data.yaml").read().replace(src, dst))
    print(f"色盤來回：{n} 張 IR → {dst}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--v2", action="store_true", help="第二版：只合成 IR（色盤來回＋圓形熱斑＋困難負樣本，§15.29）")
    ap.add_argument("--palette-only", action="store_true", help="只做色盤來回、不合成熱點（§15.43）")
    ap.add_argument("--bt601", action="store_true", help="--v2 的色盤來回改用測試集式模擬＋BT.601 轉灰階（§15.71）")
    ap.add_argument("--testlike", action="store_true", help="色盤來回改用與測試集統計對得上的模擬（§15.46）")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    if a.palette_only:
        return main_palette(a, rng)
    if a.v2:
        return main_v2(a, rng)
    src, dst = os.path.abspath(a.src), os.path.abspath(a.dst)
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst, symlinks=True)
    os.makedirs(f"{dst}/images/train_syn", exist_ok=True)
    n = {1: 0, 2: 0}
    for f in sorted(os.listdir(f"{src}/images/train")):
        stem = f[:-4]
        img = cv2.imread(f"{src}/images/train/{f}")
        h, w = img.shape[:2]
        labs = read_labels(f"{src}/labels/train/{stem}.txt", w, h)
        normal = [i for i, (k, _) in enumerate(labs) if k == 0 and cv2.contourArea(_) > 64]
        if not normal:
            continue
        ir = stem.startswith("IR")
        for i in rng.choice(normal, size=min(len(normal), int(rng.integers(1, 5))), replace=False):
            img = add_hotspot(img, labs[i][1], rng) if ir else add_crack(img, labs[i][1], rng)
            labs[i][0] = 2 if ir else 1
            n[labs[i][0]] += 1
        cv2.imwrite(f"{dst}/images/train/syn_{stem}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        with open(f"{dst}/labels/train/syn_{stem}.txt", "w") as fo:
            for k, pts in labs:
                xy = " ".join(f"{min(max(x / w, 0), 1):.6f} {min(max(y / h, 0), 1):.6f}" for x, y in pts)
                fo.write(f"{k} {xy}\n")
    os.rmdir(f"{dst}/images/train_syn")
    with open(f"{dst}/data.yaml", "w") as fo:
        fo.write(open(f"{src}/data.yaml").read().replace(src, dst))
    print(f"合成：crack {n[1]}、hotspot {n[2]} → {dst}")


if __name__ == "__main__":
    main()
