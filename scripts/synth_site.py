"""合成「假色場地」影像與模組真值，訓練場地分類器（RESULTS.md §15.97、docs/11 §2.2）。

    .venv-repro/bin/python scripts/synth_site.py --n 3000 --out cache/synth_site/train.npz

只用訓練集 IR 中標成 solar_panel 的真實模組（不用熱點模組、不用任何測試影像）：
- 底圖：同一群組的模組隨機縮放（寬 28～60 px、長寬比 1.55～1.75）排成晶格，桌台之間留黑縫；
  影像亮度＋桌台左右溫度梯度＋每片小幅偏移。
- 場地特徵（負樣本，干擾）：每片都有的接線盒亮點（同圖固定位置）、反光光暈（可跨片）、髒污小點、整片偏熱、邊緣漸層。
- 熱點（正樣本，IEC TS 62446-3 的電池級溫度階梯）：單電池方塊、相鄰多電池、點狀亮斑（含貼邊／角落）、二極體整串（1/3 片偏熱）。
- 自動拉伸對比（含飽和）→ 隨機假色色盤 → JPEG → 模組框加 ±1.5 px 抖動（模擬偵測框）→ `modules.module_inputs`。
輸出：x [N, 2, 80, 48] float16、y [N]（0／1）、kind [N]（0 正常、1 干擾、2 單電池、3 多電池、4 點狀、5 二極體）、img [N]。
"""
import argparse
import csv
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from pvvlm.modules import module_inputs, rectify_module  # noqa: E402
from pvvlm.palette import palettes  # noqa: E402

TR = "data/train_set/train"


def load_bank(per_group=1500, seed=0, exclude=()):
    """{群組: [48×80 灰階模組 float32]}：訓練 IR 中標成 solar_panel 的模組。"""
    rng = np.random.default_rng(seed)
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open("data/SolarDefectDataset_supplement/train_groups.csv"))}
    by = {}
    for p in sorted(glob.glob(f"{TR}/IR/label/*.json")):
        i = os.path.basename(p)[:-5]
        by.setdefault(grp[i], []).append(i)
    bank = {}
    for g, ids in sorted(by.items()):
        if g in exclude:
            continue
        out = []
        for i in rng.permutation(ids):
            img = cv2.imread(f"{TR}/IR/image/{i}.jpg", cv2.IMREAD_GRAYSCALE).astype(np.float32)
            for s in json.load(open(p := f"{TR}/IR/label/{i}.json", encoding="utf-8"))["shapes"]:
                if s["label"] == "solar_panel" and len(s["points"]) >= 3:
                    out.append(rectify_module(img, s["points"], 48, 80))
            if len(out) >= per_group:
                break
        bank[g] = out[:per_group]
    return bank


def load_hot_bank():
    """訓練 IR 熱點模組的正殘差：模組（校正 48×80、減自身中位數）減同圖逐像素中位樣板，取正值。"""
    out = []
    for p in sorted(glob.glob(f"{TR}/IR/label/*.json")):
        sh = [s for s in json.load(open(p, encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
        if len(sh) < 4 or not any(s["label"] == "hotspot" for s in sh):
            continue
        img = cv2.imread(f"{TR}/IR/image/{os.path.basename(p)[:-5]}.jpg", cv2.IMREAD_GRAYSCALE).astype(np.float32)
        S = np.stack([rectify_module(img, s["points"], 48, 80) for s in sh])
        Z = S - np.median(S.reshape(len(S), -1), 1)[:, None, None]
        T = np.median(Z, 0)
        for s, z in zip(sh, Z):
            if s["label"] == "hotspot":
                r = np.clip(z - T, 0, None)
                if r.max() > 10:
                    out.append(r / r.max())
    return out


def irregular_blob(w, h, rng):
    """不規則的大片斑：模糊隨機噪聲取上分位，再平滑邊緣。"""
    n = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), rng.uniform(3, 7))
    m = (n > np.percentile(n, rng.uniform(70, 92))).astype(np.float32)
    return cv2.GaussianBlur(m, (0, 0), rng.uniform(0.5, 1.5))


def cell_rect(w, h, rng, n_cells=1):
    """模組內電池格（6 × 10）上隨機 n 個相鄰電池的矩形（x0, y0, x1, y1）。"""
    cw, ch = w / 6, h / 10
    cx, cy = rng.integers(0, 6), rng.integers(0, 10)
    if n_cells == 1:
        nx = ny = 1
    else:
        nx, ny = (rng.integers(1, 3), rng.integers(1, 3)) if rng.random() < 0.5 else (1, n_cells)
    cx, cy = min(cx, 6 - nx), min(cy, 10 - ny)
    return cx * cw, cy * ch, (cx + nx) * cw, (cy + ny) * ch


def soft_rect(w, h, rect, blur):
    m = np.zeros((h, w), np.float32)
    x0, y0, x1, y1 = rect
    m[int(y0):max(int(y0) + 1, int(np.ceil(y1))), int(x0):max(int(x0) + 1, int(np.ceil(x1)))] = 1
    return cv2.GaussianBlur(m, (0, 0), blur) if blur > 0 else m


def gauss(w, h, cx, cy, r):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r ** 2))


V8 = False  # --v8（§15.112）：真實熱點殘差佔 50%，貼上時加平移、局部裁切、尺度變化
V7 = False  # --v7（§15.110）：貼上訓練集真實熱點的殘差（NSA 式）＋不規則飽和斑
HOT_BANK = []  # 訓練集熱點模組減同圖樣板後的正殘差（48×80）
V6 = False  # --v6（§15.109）：佔模組 1/4～1/2、飽和成白的大區塊（S099 漏掉的真熱點）
V3 = False  # --v3（§15.101）：沿邊拉長的大亮斑（S099 證實場地分類器漏掉這一型真熱點）
V2 = False  # --v2（§15.99）：測試尺度的模組、第二組重複亮點、垂直梯度、較弱熱點、相機模糊


def make_image(bank, rng):
    g = list(bank)[rng.integers(len(bank))]
    mods = bank[g]
    w = int(rng.integers(30, 46)) if V2 and rng.random() < 0.6 else int(rng.integers(28, 61))
    h = int(round(w * rng.uniform(1.55, 1.75)))
    rows, tables, per_t = int(rng.integers(3, 9)), int(rng.integers(1, 5)), int(rng.integers(2, 6))
    gap, seam = int(rng.integers(6, 30)), int(rng.integers(1, 3))
    W = tables * (per_t * (w + seam)) + (tables + 1) * gap
    H = rows * (h + seam) + 2 * gap
    canvas = np.zeros((H, W), np.float32)
    fg = np.zeros((H, W), bool)
    base = rng.uniform(90, 150)
    jb = []  # 接線盒：同圖固定位置
    if rng.random() < 0.85:
        for _ in range(rng.integers(1, 4)):
            jb.append((rng.uniform(0.2, 0.8), rng.uniform(0.03, 0.15), rng.uniform(0.8, 2.0)))
        if V2 and rng.random() < 0.4:  # 第二組重複亮點（模組底部的固定件）
            jb.append((rng.uniform(0.2, 0.8), rng.uniform(0.85, 0.97), rng.uniform(0.6, 1.5)))
        jb_amp = rng.uniform(15, 80)
    boxes, labels, kinds = [], [], []
    p_hot = rng.uniform(0.0, 0.12)
    for t in range(tables):
        grad = rng.uniform(-35, 35)  # 桌台左右溫度梯度
        vgrad = rng.uniform(-25, 25) if V2 else 0.0  # 上下溫度梯度
        for c in range(per_t):
            for r in range(rows):
                x = gap + t * (per_t * (w + seam) + gap) + c * (w + seam)
                y = gap + r * (h + seam)
                m = cv2.resize(mods[rng.integers(len(mods))], (w, h), interpolation=cv2.INTER_AREA)
                m = (m - np.median(m)) * rng.uniform(0.6, 1.4) + base + grad * (c / max(per_t - 1, 1) - 0.5) \
                    + vgrad * (r / max(rows - 1, 1) - 0.5) + rng.normal(0, 4)
                for fx, fy, rr in jb:
                    m += jb_amp * gauss(w, h, fx * w, fy * h, rr * w / 40)
                kind, lab = 0, 0
                u = rng.random()
                if u < p_hot:
                    kind = int(rng.choice([2, 3, 4, 5, 6, 8, 9], p=[0.1, 0.05, 0.1, 0.05, 0.1, 0.5, 0.1])) if V8 else \
                        int(rng.choice([2, 3, 4, 5, 6, 8, 9], p=[0.15, 0.1, 0.15, 0.05, 0.15, 0.3, 0.1])) if V7 else \
                        int(rng.choice([2, 3, 4, 5, 6, 7], p=[0.2, 0.1, 0.2, 0.1, 0.2, 0.2])) if V6 else \
                        int(rng.choice([2, 3, 4, 5, 6], p=[0.25, 0.15, 0.25, 0.1, 0.25])) if V3 else \
                        int(rng.choice([2, 3, 4, 5], p=[0.35, 0.2, 0.3, 0.15]))
                    lab = 1
                    if kind == 2:
                        m += rng.uniform(15 if V2 else 25, 110) * soft_rect(w, h, cell_rect(w, h, rng, 1), rng.uniform(0, 0.8))
                    elif kind == 3:
                        m += rng.uniform(20, 80) * soft_rect(w, h, cell_rect(w, h, rng, int(rng.integers(2, 5))),
                                                             rng.uniform(0, 1.0))
                    elif kind == 4:
                        edge = rng.random() < 0.4
                        cx = rng.uniform(0.02, 0.15) * w if edge and rng.random() < 0.5 else rng.uniform(0.1, 0.9) * w
                        cy = rng.uniform(0.02, 0.15) * h if edge else rng.uniform(0.1, 0.9) * h
                        m += rng.uniform(40, 160) * gauss(w, h, cx, cy, rng.uniform(0.8, 2.5))
                    elif kind == 5:
                        k = int(rng.integers(0, 3))
                        m += rng.uniform(10, 35) * soft_rect(w, h, (k * w / 3, 0, (k + 1) * w / 3, h), 0.8)
                    elif kind == 8:  # 真實熱點殘差（NSA 式）：隨機翻轉、縮放強度
                        r = HOT_BANK[rng.integers(len(HOT_BANK))]
                        if rng.random() < 0.5: r = r[:, ::-1]
                        if rng.random() < 0.5: r = r[::-1]
                        r = cv2.resize(np.ascontiguousarray(r), (w, h), interpolation=cv2.INTER_LINEAR)
                        if V8:  # 尺度 0.7～1.3、平移、局部裁切
                            sc = rng.uniform(0.7, 1.3)
                            M = np.float32([[sc, 0, (1 - sc) * w / 2 + rng.normal(0, w * 0.15)],
                                            [0, sc, (1 - sc) * h / 2 + rng.normal(0, h * 0.15)]])
                            r = cv2.warpAffine(r, M, (w, h))
                            if rng.random() < 0.3:
                                yy, xx = np.mgrid[0:h, 0:w]
                                r = r * ((xx > rng.uniform(0, w)) if rng.random() < 0.5 else (yy > rng.uniform(0, h)))
                        m += rng.uniform(40, 160) * r
                    elif kind == 9:  # 不規則飽和斑
                        m += rng.uniform(70, 200) * irregular_blob(w, h, rng)
                    elif kind == 7:  # 大片飽和區塊：沿電池格、佔 1/4～1/2 模組
                        nx, ny = int(rng.integers(2, 5)), int(rng.integers(3, 7))
                        cx0, cy0 = int(rng.integers(0, 6 - min(nx, 6) + 1)), int(rng.integers(0, 10 - ny + 1))
                        rect = (cx0 * w / 6, cy0 * h / 10, (cx0 + min(nx, 6)) * w / 6, (cy0 + ny) * h / 10)
                        m += rng.uniform(80, 200) * soft_rect(w, h, rect, rng.uniform(0.3, 1.2))
                    else:  # kind 6：沿某一條邊拉長的大亮斑，中心在邊上（一半落在模組外）
                        side = int(rng.integers(0, 4))
                        L, S_ = rng.uniform(2.0, 5.0), rng.uniform(0.9, 1.8)
                        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
                        if side in (0, 1):  # 左、右邊：沿 y 拉長
                            cx = (0 if side == 0 else w - 1) + rng.normal(0, 0.8); cy = rng.uniform(0.1, 0.9) * h
                            blob = np.exp(-((xx - cx) ** 2 / (2 * S_ ** 2) + (yy - cy) ** 2 / (2 * (S_ * L) ** 2)))
                        else:  # 上、下邊：沿 x 拉長
                            cy = (0 if side == 2 else h - 1) + rng.normal(0, 0.8); cx = rng.uniform(0.1, 0.9) * w
                            blob = np.exp(-((yy - cy) ** 2 / (2 * S_ ** 2) + (xx - cx) ** 2 / (2 * (S_ * L) ** 2)))
                        m += rng.uniform(60, 180) * blob
                elif u < p_hot + 0.15:
                    kind = 1
                    v = rng.random()
                    if v < 0.3:  # 整片偏熱
                        m += rng.uniform(10, 35)
                    elif v < 0.6:  # 髒污小點
                        m += rng.choice([-1, 1]) * rng.uniform(10, 30) * gauss(w, h, rng.uniform(0, w), rng.uniform(0, h), 0.8)
                    else:  # 邊緣漸層
                        ramp = np.linspace(0, 1, w)[None, :] if rng.random() < 0.5 else np.linspace(0, 1, h)[:, None]
                        m += rng.uniform(10, 30) * (ramp if rng.random() < 0.5 else ramp[::-1] if ramp.shape[0] > 1 else ramp[:, ::-1])
                canvas[y:y + h, x:x + w] = m
                fg[y:y + h, x:x + w] = True
                boxes.append(np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]))
                labels.append(lab)
                kinds.append(kind)
    if rng.random() < 0.4:  # 反光光暈（可跨片）
        canvas += rng.uniform(10, 40) * gauss(W, H, rng.uniform(0, W), rng.uniform(0, H), rng.uniform(0.7, 2) * w)
    # 自動拉伸（含飽和）→ 假色 → JPEG
    v = canvas[fg]
    lo, hi = np.percentile(v, rng.uniform(0, 5)), np.percentile(v, rng.uniform(93, 99.9))
    g8 = np.clip((canvas - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
    names = sorted(palettes())
    bgr = palettes()[names[rng.integers(len(names))]][g8][..., ::-1].astype(np.uint8)
    bgr[~fg] = 0
    if V2 and rng.random() < 0.6:  # 相機模糊
        bgr = cv2.GaussianBlur(bgr, (0, 0), rng.uniform(0.3, 0.9))
        bgr[~fg] = 0
    ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(85, 96))])
    bgr = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    jit = [b + rng.normal(0, 1.5, b.shape).astype(np.float32) for b in boxes]
    return bgr, jit, np.array(labels), np.array(kinds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="cache/synth_site/train.npz")
    ap.add_argument("--preview", type=int, default=6, help="另存幾張合成影像預覽")
    ap.add_argument("--v2", action="store_true", help="第二版合成（§15.99）")
    ap.add_argument("--v8", action="store_true", help="真實熱點殘差 50%＋平移裁切尺度（§15.112；需搭配 --v7）")
    ap.add_argument("--v7", action="store_true", help="貼上真實熱點殘差＋不規則飽和斑（§15.110）")
    ap.add_argument("--v6", action="store_true", help="加入大片飽和區塊（§15.109；需搭配 --v3）")
    ap.add_argument("--v3", action="store_true", help="加入沿邊拉長的大亮斑（§15.101）")
    ap.add_argument("--exclude", default="", help="不放進模組庫的群組，逗號分隔（嚴格驗證：排除有熱點的 G01～G04）")
    a = ap.parse_args()
    global V2, V3, V6, V7, V8, HOT_BANK
    V2, V3, V6, V7, V8 = a.v2, a.v3, a.v6, a.v7, a.v8
    if V7:
        HOT_BANK = load_hot_bank()
        print("真實熱點殘差庫：", len(HOT_BANK), flush=True)
    rng = np.random.default_rng(a.seed)
    bank = load_bank(seed=a.seed, exclude=tuple(g for g in a.exclude.split(",") if g))
    print("模組庫：", {g: len(v) for g, v in bank.items()}, flush=True)
    X, Y, K, I = [], [], [], []
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for n in range(a.n):
        bgr, boxes, y, k = make_image(bank, rng)
        X.append(module_inputs(bgr, boxes).astype(np.float16))
        Y.append(y), K.append(k), I.append(np.full(len(y), n))
        if n < a.preview:
            cv2.imwrite(os.path.join(os.path.dirname(a.out), f"preview_{n}.jpg"), bgr)
        if n % 500 == 0:
            print(n, flush=True)
    np.savez_compressed(a.out, x=np.concatenate(X), y=np.concatenate(Y), kind=np.concatenate(K), img=np.concatenate(I))
    y = np.concatenate(Y)
    print(f"→ {a.out}：{len(y)} 片模組、正樣本 {y.sum()}（{y.mean():.3f}）")


if __name__ == "__main__":
    main()
