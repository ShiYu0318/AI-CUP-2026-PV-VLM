"""產生 kaggle/pv_train.ipynb（docs/12）。改 notebook 請改這支再重跑：

    .venv-repro/bin/python kaggle/make_notebook.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

MD_INTRO = r"""# AI CUP 2026 PV：大模型訓練（Kaggle 2×T4）

**做什麼**：兩張 T4 各跑一條工作佇列（不用 DDP，兩個獨立行程）。
- GPU0：第一階段分割模型（框模組），訓練完自動對測試集推論，輸出與本機管線（`scripts/run_pipeline.py`）**同格式**的預測檔。
- GPU1：第二階段分類器（判斷每片模組是不是裂痕／熱點），輸出權重與驗證報告。
全部帶回本機用 `scripts/kaggle_import.py` 匯入。

| 工作 | 模型 | 資料 | 解析度 | epoch |
|---|---|---|---:|---:|
| `yolo_all` | YOLO26x-seg（最大的 YOLO26） | 全部 2092 張 | 1024 | 100 |
| `cls_crack` | DINOv2-L／B 全微調（官方 4 折比較兩種骨幹 → 較好者用全資料重訓） | EO 模組小圖 | 224×350 | 10 |
| `cls_hot` | DINOv2-L 全微調，InfraredSolarModules（2 萬張、MIT）12 類 → 熱異常機率 | 外部資料；**驗證＝我們整個訓練集的 IR 模組**（沒訓練過，跨場地） | 126×210 | 6 |
| `yolo_of0`～`yolo_of3`（預設不排） | YOLO26x-seg | 官方 12 組 4 折 | 1024 | 100 |

分割推論：第一輪 1024 ＋ 依模組大小放大（最大 3072，多尺度）；四邊形兩種（DP `quad`、直線擬合 `linefit`），與本機 S083 起的 panel 混合一致。
熱點分類器的正類＝Cell、Cell-Multi、Hot-Spot（-Multi）、Diode（-Multi）、Cracking；負類＝No-Anomaly、Shadowing、Vegetation、Soiling、
Offline-Module（整片偏熱——S087 證實不算熱點）。每片小圖先標準化，只看模組內的相對溫度。

**怎麼用**
1. 上傳資料集：本機跑 `scripts/kaggle_pack.py` 產生 `cache/kaggle/pv-vlm-data.zip` → Kaggle「New Dataset」上傳。
2. 這本 notebook：右側 **Accelerator = GPU T4 ×2**、**Internet = On**（要下載 YOLO26x、DINOv2 權重與 InfraredSolarModules）、Add Input 加上剛才的資料集。
3. 「Save Version → Save & Run All (Commit)」：背景跑，最多 12 小時；時間到前會自動停下、保存。
4. **續訓**：下一次 Commit 前，Add Input 再加上**這本 notebook 前一版的輸出**（Your Work → Notebook output）——會自動從斷點接著訓練／推論，做完的工作直接跳過。
5. 全部做完後下載輸出（`runs/`），本機 `scripts/kaggle_import.py <輸出資料夾>`。

⚠️ 測試影像只用來推論，不進任何訓練（競賽規則、N15）。
"""

CONFIG = r'''# ===== 設定 =====
import os
SMOKE = os.environ.get("PV_SMOKE") == "1"   # 本機小規模測試（kaggle/make_notebook.py 的說明）
SESSION_HOURS = 11.3                          # Kaggle 單次上限 12 小時，留 40 分鐘給收尾與存檔
if SMOKE:
    SESSION_HOURS = float(os.environ.get("PV_SMOKE_HOURS", "1.0"))

YOLO_HYP = dict(degrees=10.0, perspective=0.0005, flipud=0.5, fliplr=0.5, scale=0.5,  # 與本機 all_3cls_s1024 相同的增強（§15.27）
                mosaic=1.0, close_mosaic=15, cos_lr=True, patience=0, seed=0, deterministic=True,
                optimizer="auto", amp=True, cache="ram", workers=2, plots=False, val=True)

JOBS = {
    "yolo_all":   dict(kind="yolo",   split="all", model="yolo26x-seg.pt", imgsz=1024, epochs=100, batch=[4, 2]),
    # 第二階段分類器（GPU1）
    "cls_crack": dict(kind="cls_crack", split="all", backbones=["facebook/dinov2-large", "facebook/dinov2-base"],
                      size=[224, 350], epochs=10, bs=16, lr_bb=1e-5, lr_head=1e-3, pos_rep=3, neg_ratio=3),
    "cls_hot": dict(kind="cls_hot", split="all", backbones=["facebook/dinov2-large"], size=[126, 210], epochs=6, bs=32,
                    lr_bb=2e-5, lr_head=1e-3,
                    ism_url="https://raw.githubusercontent.com/RaptorMaps/InfraredSolarModules/master/2020-02-14_InfraredSolarModules.zip",
                    pos=["Cell", "Cell-Multi", "Hot-Spot", "Hot-Spot-Multi", "Diode", "Diode-Multi", "Cracking"]),
    **{f"yolo_of{k}": dict(kind="yolo", split=f"of{k}", model="yolo26x-seg.pt", imgsz=1024, epochs=100, batch=[4, 2])
       for k in range(4)},
}
# 每張 GPU 一條佇列，依序做；做完的（含上一版輸出裡做完的）自動跳過
# 官方 4 折（yolo_of0～3）只用於離線評估與集成；配額有限（每週 30 小時）時不排，需要時加回佇列
GPU_QUEUES = {0: ["yolo_all"],
              1: ["cls_crack", "cls_hot"]}

if SMOKE:  # 本機：最小模型、1 個 epoch、幾張影像
    for j in JOBS.values():
        j["epochs"] = 1
        if j["kind"] == "yolo":
            j.update(batch=[2], imgsz=320, model=os.environ.get("PV_SMOKE_YOLO", "yolo26n-seg.pt"))
        else:
            j.update(backbones=["facebook/dinov2-small"], bs=4, smoke_limit=int(os.environ.get("PV_SMOKE_LIMIT", "40")))
    YOLO_HYP.update(cache=False, workers=0)
    GPU_QUEUES = {0: ["yolo_all", "yolo_of0"], 1: ["cls_crack", "cls_hot"]}
    if os.environ.get("PV_SMOKE_EPOCHS"):
        for j in JOBS.values():
            j["epochs"] = int(os.environ["PV_SMOKE_EPOCHS"])
    if os.environ.get("PV_SMOKE_QUEUE"):
        GPU_QUEUES = {0: os.environ["PV_SMOKE_QUEUE"].split(",")}
'''

SETUP = r'''# ===== 環境 =====
import glob, json, shutil, subprocess, sys, time
T0 = time.time()
DEADLINE = T0 + SESSION_HOURS * 3600
WORK = os.environ.get("PV_WORK", "/kaggle/working")
os.makedirs(WORK, exist_ok=True)

if not SMOKE:
    # 固定 torch／torchvision 為 Kaggle 映像的版本，避免被依賴升級成不相容的 CUDA 版本
    import torch, torchvision
    with open(f"{WORK}/constraints.txt", "w") as f:
        f.write(f"torch=={torch.__version__}\ntorchvision=={torchvision.__version__}\n")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-c", f"{WORK}/constraints.txt",
                    "ultralytics==8.4.174"], check=True)  # DINOv2 用 Kaggle 映像內建的 transformers

import torch
N_GPU = torch.cuda.device_count()
print("GPU：", N_GPU, [torch.cuda.get_device_name(i) for i in range(N_GPU)])
if not SMOKE:
    assert N_GPU >= 1, "沒有 GPU：右側 Accelerator 請選 GPU T4 x2"
if N_GPU <= 1:  # 只有一張卡：兩條佇列串起來
    GPU_QUEUES = {0: [j for q in GPU_QUEUES.values() for j in q]}

# 資料集位置（Kaggle：/kaggle/input/<資料集名稱>/pvdata）
cands = glob.glob(os.environ.get("PV_DATA_GLOB", "/kaggle/input/**/pvdata/meta.json"), recursive=True)
assert cands, "找不到資料集：Add Input 加上 scripts/kaggle_pack.py 產生的資料集（內含 pvdata/meta.json）"
DATA = os.path.dirname(cands[0])
print("資料：", DATA, json.load(open(cands[0]))["splits"])
'''

RESTORE = r'''# ===== 續訓：從上一版輸出把 runs/ 搬回來 =====
RUNS = f"{WORK}/runs"
os.makedirs(RUNS, exist_ok=True)

def progress(d):
    """一個工作資料夾的進度（越大越新）：做完推論 > 做完訓練 > 已完成的 epoch 數。"""
    s = json.load(open(f"{d}/state.json")) if os.path.exists(f"{d}/state.json") else {}
    return (s.get("infer_done", False), s.get("train_done", False), s.get("epoch", -1))

for prev in glob.glob(os.environ.get("PV_PREV_GLOB", "/kaggle/input/**/runs/*/state.json"), recursive=True):
    src = os.path.dirname(prev); name = os.path.basename(src); dst = f"{RUNS}/{name}"
    if not os.path.exists(dst) or progress(src) > progress(dst):
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        print(f"續訓：{name} ← {src}  {progress(dst)}")
'''

DATASETS = r'''# ===== 每個切分建一個 YOLO 資料夾（symlink 到影像池） =====
DS = f"{WORK}/ds" if SMOKE else "/tmp/pv_ds"  # 不放 /kaggle/working：symlink 指向的影像不能被當成輸出存檔；路徑每次相同，續訓才找得到
NAMES = ["solar_panel", "crack", "hotspot"]
os.makedirs(DS, exist_ok=True)

def build_split(split):
    root = f"{DS}/{split}"
    if os.path.exists(f"{root}/data.yaml"):
        return root
    for part in ("train", "val"):
        names = open(f"{DATA}/splits/{split}_{part}.txt").read().split()
        if SMOKE:
            names = names[:8] if part == "train" else names[:4]
        for sub, ext in (("images", ".jpg"), ("labels", ".txt")):
            os.makedirs(f"{root}/{sub}/{part}", exist_ok=True)
            for n in names:
                src = f"{DATA}/{sub}/{n[:-4]}{ext}"
                os.symlink(src, f"{root}/{sub}/{part}/{n[:-4]}{ext}")
    with open(f"{root}/data.yaml", "w") as f:
        f.write(f"path: {root}\ntrain: images/train\nval: images/val\nnames:\n"
                + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    return root

# 推論用的影像集合：測試集、官方折驗證集（原圖／假色模擬／遠景）
def infer_sets(job):
    sets = {"test": f"{DATA}/test/*/image/*.jpg"}
    if job["split"].startswith("of"):
        k = job["split"][2:]
        orig = f"{DS}/ocv_of{k}_orig"
        if not os.path.exists(orig):
            os.makedirs(orig)
            names = open(f"{DATA}/splits/of{k}_val.txt").read().split()
            for n in names:
                os.symlink(f"{DATA}/images/{n}", f"{orig}/{n}")
        sets.update({f"ocv_of{k}_orig": f"{orig}/*.jpg",
                     f"ocv_of{k}_palette": f"{DATA}/ocv/of{k}/palette/*.jpg",
                     f"ocv_of{k}_zoom": f"{DATA}/ocv/of{k}/zoom/*.jpg"})
    if SMOKE:  # 每個集合只取前 3 張
        for s, g in list(sets.items()):
            d = f"{DS}/smoke_{s}"
            if not os.path.exists(d):
                os.makedirs(d)
                for p in sorted(glob.glob(g))[:3]:
                    sub = os.path.relpath(p, f"{DATA}/test") if s == "test" else os.path.basename(p)
                    os.makedirs(os.path.dirname(f"{d}/{sub}"), exist_ok=True)
                    os.symlink(p, f"{d}/{sub}")
            sets[s] = f"{d}/*/image/*.jpg" if s == "test" else f"{d}/*.jpg"
    return sets

for name in {j for q in GPU_QUEUES.values() for j in q}:
    if JOBS[name]["kind"] == "yolo":
        build_split(JOBS[name]["split"])
print("資料夾：", sorted(os.listdir(DS)))
'''

WORKER = r'''# ===== 單一工作的執行程式（每個工作一個子行程，只看得到一張 GPU） =====
WORKER_SRC = r"""
import glob, json, os, subprocess, sys, time
import numpy as np

# ⚠️ 執行碼都在檔尾的 __main__ 區塊：DataLoader 子行程用 spawn 時會重新匯入本檔，頂層不能有副作用
def save():
    if st.get("weights"):
        st["weights_rel"] = os.path.relpath(st["weights"], run)
    json.dump(st, open(STATE + ".tmp", "w"), indent=1); os.replace(STATE + ".tmp", STATE)
def log(*a):
    print(f"[{name} {time.strftime('%H:%M:%S')}]", *a, flush=True)

# ---------------- YOLO ----------------
def train_yolo():
    from ultralytics import YOLO
    last = f"{run}/yolo/weights/last.pt"
    def on_epoch(tr):
        st["epoch"] = int(tr.epoch); st["epochs"] = int(tr.epochs); st["t_epoch"] = time.time(); save()
    if os.path.exists(last):
        log("從 last.pt 續訓", st.get("epoch"))
        m = YOLO(last); m.add_callback("on_fit_epoch_end", on_epoch); m.train(resume=True)
    else:
        for b in job["batch"]:
            try:
                m = YOLO(job["model"]); m.add_callback("on_fit_epoch_end", on_epoch)
                m.train(data=job["data"], epochs=job["epochs"], imgsz=job["imgsz"], batch=b, device=DEV,
                        project=run, name="yolo", exist_ok=True, **job["hyp"])
                st["batch"] = b
                break
            except Exception as e:  # noqa: BLE001
                if "out of memory" not in str(e).lower() or os.path.exists(last):
                    raise
                log(f"batch {b} OOM，改小")
                import torch; torch.cuda.empty_cache()
    st["weights"] = last; st["train_done"] = True; save()

def infer_yolo(sets):
    w = st["weights"]; imgsz = job["imgsz"]; k = imgsz / 768
    for s, g in sets.items():
        for shape in ("quad", "linefit"):
            d = f"{run}/preds/{s}/{shape}"; os.makedirs(d, exist_ok=True)
            base = [sys.executable, f"{job['tools']}/yolo_predict.py", "--weights", w, "--images", g,
                    "--device", DEV, "--imgsz", str(imgsz), "--shape", shape, "--batch", "4"]
            if not os.path.exists(f"{d}/pred768.json"):
                subprocess.run(base + ["--out", f"{d}/pred768.json"], check=True)
            if not os.path.exists(f"{d}/pred_ad.json"):
                subprocess.run(base + ["--adaptive", f"{d}/pred768.json", "--out", f"{d}/pred_ad.json",
                                       "--target-eo", f"{127.0 * k:.1f}", "--target-ir", f"{184.0 * k:.1f}"], check=True)
            log("推論完成", s, shape)

# ---------------- 第二階段分類器（DINOv2 全微調） ----------------
import torch
import torch.nn.functional as F

MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)

def quad_of(vals, W, H):
    # YOLO-seg 標註（正規化座標）→ 像素四邊形，左上起順時針；非四點取最小外接矩形
    import cv2
    p = np.array(vals, np.float32).reshape(-1, 2) * np.float32([W, H])
    if len(p) != 4:
        p = cv2.boxPoints(cv2.minAreaRect(p))
    c = p.mean(0); p = p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))]
    return np.roll(p, -int(np.argmin(p[:, 0] + p[:, 1])), 0).astype(np.float32)

def rectify(img, q, w, h, margin=0.0):
    # 模組透視校正成 w×h 直式小圖（橫式轉 90 度）；margin＝四周外擴比例
    import cv2
    if margin:
        c = q.mean(0); q = c + (q - c) * (1 + margin)
    land = np.linalg.norm(q[1] - q[0]) > np.linalg.norm(q[3] - q[0])
    dst = np.float32([[0, 0], [h, 0], [h, w], [0, w]]) if land else np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    M = cv2.getPerspectiveTransform(q.astype(np.float32), dst)
    out = cv2.warpPerspective(img, M, (h, w) if land else (w, h), flags=cv2.INTER_LINEAR)
    return np.ascontiguousarray(np.rot90(out) if land else out)

def modules_of(names, prefix, pos_cls):
    # [(影像名, 標註行號, 四邊形, 0/1)]：只取檔名以 prefix 開頭的影像；類別 == pos_cls 為 1
    from PIL import Image
    out = []
    for n in names:
        if not n.startswith(prefix):
            continue
        W, H = Image.open(f"{job['pool']}/images/{n}").size
        for i, line in enumerate(open(f"{job['pool']}/labels/{n[:-4]}.txt")):
            v = line.split()
            if len(v) >= 7:
                out.append((n, i, quad_of(v[1:], W, H), int(int(v[0]) == pos_cls)))
    return out

def split_names(split, part):
    names = open(f"{job['pool']}/splits/{split}_{part}.txt").read().split()
    if job.get("smoke_limit"):  # 本機測試：EO、IR 各取前 N 張
        L = job["smoke_limit"]
        return [n for n in names if n.startswith("EO_")][:L] + [n for n in names if n.startswith("IR_")][:L]
    return names

class CropDS(torch.utils.data.Dataset):
    # mode：eo＝RGB、ImageNet 正規化；ir＝灰階、每片標準化（只看相對溫度）；ism＝外部資料的單模組影像
    def __init__(self, items, mode, size, train):
        self.items, self.mode, self.size, self.train = items, mode, size, train
        self.pool = job["pool"]  # 存在實例裡：spawn 的子行程沒有全域 job
        self._cache = (None, None)
    def __len__(self):
        return len(self.items)
    def _img(self, n):
        import cv2
        if self._cache[0] != n:
            self._cache = (n, cv2.imread(f"{self.pool}/images/{n}"))
        return self._cache[1]
    def __getitem__(self, i):
        import cv2
        w, h = self.size
        it = self.items[i]
        if self.mode == "ism":
            g = cv2.imread(it[0], cv2.IMREAD_GRAYSCALE).astype(np.float32)
            if g.shape[1] > g.shape[0]:
                g = np.rot90(g)
            c = cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC); y = it[1]
        else:
            n, _, q, y = it
            c = rectify(self._img(n), q, w, h, np.random.uniform(0, 0.08) if self.train else 0.04).astype(np.float32)
        if self.train:
            if np.random.rand() < 0.5: c = c[:, ::-1]
            if np.random.rand() < 0.5: c = c[::-1]
            c = c * np.random.uniform(0.8, 1.2) + np.random.uniform(-20, 20)
        if self.mode == "eo":
            x = (np.clip(c[..., ::-1], 0, 255) / 255.0 - MEAN) / STD
        else:
            g = c if c.ndim == 2 else c.mean(2)
            g = (g - g.mean()) / (g.std() + 1e-3)
            x = np.repeat(g[..., None], 3, 2)
        return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).float(), int(y)

class Net(torch.nn.Module):
    def __init__(self, bb, n_out):
        super().__init__()
        from transformers import AutoModel
        self.bb = AutoModel.from_pretrained(bb)
        self.bb.gradient_checkpointing_enable()  # 用重算換記憶體：ViT-L 全微調在 T4（14.5GB）上才放得下
        d = self.bb.config.hidden_size
        self.head = torch.nn.Sequential(torch.nn.LayerNorm(2 * d), torch.nn.Dropout(0.2), torch.nn.Linear(2 * d, n_out))
    def forward(self, x):
        h = self.bb(pixel_values=x).last_hidden_state
        return self.head(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1))

def cls_dev():
    return "cuda" if DEV != "cpu" and torch.cuda.is_available() else "cpu"

def fit(bb, n_out, make_epoch_ds, epochs):
    # OOM 時批次減半重來（最低 8）；成功的批次記在 state，續訓沿用
    import gc
    while True:
        try:
            return _fit(bb, n_out, make_epoch_ds, epochs)
        except torch.OutOfMemoryError:
            if job["bs"] <= 8:
                raise
            job["bs"] //= 2; st["bs"] = job["bs"]; save()
            log(f"OOM → 批次改為 {job['bs']}")
            gc.collect(); torch.cuda.empty_cache()

def _fit(bb, n_out, make_epoch_ds, epochs):
    # make_epoch_ds(ep) → 這個 epoch 的 Dataset（裂痕每個 epoch 重新抽負樣本）
    dev = cls_dev(); torch.manual_seed(0); np.random.seed(0)
    model = Net(bb, n_out).to(dev)
    n_step = epochs * max(1, len(make_epoch_ds(0)) // job["bs"])
    opt = torch.optim.AdamW([{"params": model.bb.parameters(), "lr": job["lr_bb"]},
                             {"params": model.head.parameters(), "lr": job["lr_head"]}], weight_decay=0.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[job["lr_bb"], job["lr_head"]], total_steps=n_step + 1,
                                              pct_start=0.1, anneal_strategy="cos")
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    for ep in range(epochs):
        model.train(); tot = 0.0; nb = 0
        dl = torch.utils.data.DataLoader(make_epoch_ds(ep), job["bs"], shuffle=True, drop_last=True,
                                         num_workers=job.get("workers", 2))
        for x, y in dl:
            with torch.autocast(device_type=dev, dtype=torch.float16, enabled=dev == "cuda"):
                loss = F.cross_entropy(model(x.to(dev)).float(), y.to(dev), label_smoothing=0.05)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step(); tot += float(loss); nb += 1
        log(f"{bb} epoch {ep + 1}/{epochs} loss {tot / max(nb, 1):.4f}")
    return model

@torch.no_grad()
def predict(model, ds, pos_idx):
    # 回傳每個樣本的正類機率（pos_idx：正類在輸出中的索引清單）
    dev = cls_dev(); model.eval(); out = []
    for x, _ in torch.utils.data.DataLoader(ds, 64, shuffle=False, num_workers=job.get("workers", 2)):
        with torch.autocast(device_type=dev, dtype=torch.float16, enabled=dev == "cuda"):
            p = model(x.to(dev)).float().softmax(1)
        out += p[:, pos_idx].sum(1).cpu().tolist()
    return np.asarray(out)

def metrics(y, p):
    # AUC（Mann-Whitney，同分取平均名次）與 AP（依分數排序的 precision 在每個正樣本處的平均）；不依賴 sklearn
    y = np.asarray(y).astype(int); p = np.asarray(p, float)
    if len(y) == 0 or y.min() == y.max():
        return {"n": int(len(y)), "pos": int(y.sum())}
    order = np.argsort(p, kind="mergesort"); r = np.empty(len(p)); sp = p[order]
    i = 0
    while i < len(p):
        j = i
        while j + 1 < len(p) and sp[j + 1] == sp[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    npos = y.sum(); nneg = len(y) - npos
    auc = (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)
    ys = y[np.argsort(-p, kind="mergesort")]; tp = np.cumsum(ys)
    ap = float((tp / np.arange(1, len(ys) + 1))[ys == 1].mean())
    return {"n": int(len(y)), "pos": int(npos), "auc": round(float(auc), 4), "ap": round(ap, 4)}

def save_model(model, path):
    torch.save({k: v.half() for k, v in model.state_dict().items()}, path)

def crack_epoch_ds(items):
    pos = [it for it in items if it[3]]; neg = [it for it in items if not it[3]]
    def make(ep):
        rng = np.random.default_rng(ep)
        k = min(len(neg), max(1, job["neg_ratio"] * job["pos_rep"] * len(pos)))
        sel = [neg[i] for i in rng.choice(len(neg), k, replace=False)] if neg else []
        return CropDS(pos * job["pos_rep"] + sel, "eo", job["size"], True)
    return make

def train_cls_crack():
    out = f"{run}/cls"; os.makedirs(out, exist_ok=True)
    rep = st.setdefault("report", {})
    # 1. 官方 4 折比較骨幹（每折做完就存，續訓從下一折開始）
    for bb in job["backbones"]:
        for k in range(4):
            key = f"{bb}|of{k}"
            if key in rep:
                continue
            tr = modules_of(split_names(f"of{k}", "train"), "EO_", 1)
            va = modules_of(split_names(f"of{k}", "val"), "EO_", 1)
            if not any(it[3] for it in va) or not any(it[3] for it in tr):
                rep[key] = {"skip": "驗證或訓練沒有裂痕"}; save(); continue
            model = fit(bb, 2, crack_epoch_ds(tr), job["epochs"])
            p = predict(model, CropDS(va, "eo", job["size"], False), [1])
            rep[key] = metrics([it[3] for it in va], p)
            json.dump({f"{n}#{i}": round(float(v), 5) for (n, i, _, _), v in zip(va, p)},
                      open(f"{out}/oof_{bb.split('/')[-1]}_of{k}.json", "w"))
            log("裂痕", key, rep[key]); save()
            del model; torch.cuda.empty_cache()
    # 2. 選骨幹：有裂痕的折的平均 AP
    def score(bb):
        aps = [rep[f"{bb}|of{k}"]["ap"] for k in range(4) if "ap" in rep.get(f"{bb}|of{k}", {})]
        return float(np.mean(aps)) if aps else -1
    best = max(job["backbones"], key=score)
    st["best_backbone"] = best; st["cv_ap"] = {bb: score(bb) for bb in job["backbones"]}; save()
    log("裂痕：選用", best, st["cv_ap"])
    # 3. 全資料重訓
    items = modules_of(split_names("all", "train"), "EO_", 1)
    model = fit(best, 2, crack_epoch_ds(items), job["epochs"])
    path = f"{out}/crack_{best.split('/')[-1]}_all.pt"; save_model(model, path)
    st["weights"] = path; st["train_done"] = True; save()

def train_cls_hot():
    import urllib.request, zipfile
    out = f"{run}/cls"; os.makedirs(out, exist_ok=True)
    ism = f"{run}/ism"
    if not os.path.exists(f"{ism}/InfraredSolarModules/module_metadata.json"):
        os.makedirs(ism, exist_ok=True)
        urllib.request.urlretrieve(job["ism_url"], f"{ism}/ism.zip")
        zipfile.ZipFile(f"{ism}/ism.zip").extractall(ism); os.remove(f"{ism}/ism.zip")
    root = f"{ism}/InfraredSolarModules"
    meta = json.load(open(f"{root}/module_metadata.json"))
    classes = sorted({v["anomaly_class"] for v in meta.values()})
    items = [(f"{root}/{v['image_filepath']}", classes.index(v["anomaly_class"])) for k, v in sorted(meta.items())]
    if job.get("smoke_limit"):
        items = items[::max(1, len(items) // (job["smoke_limit"] * 5))]
    rng = np.random.default_rng(0); idx = rng.permutation(len(items)); nv = len(items) // 10
    tr = [items[i] for i in idx[nv:]]; va = [items[i] for i in idx[:nv]]
    pos_idx = [classes.index(c) for c in job["pos"] if c in classes]
    bb = job["backbones"][0]
    model = fit(bb, len(classes), lambda ep: CropDS(tr, "ism", job["size"], True), job["epochs"])
    # 外部資料自己的驗證（10% 保留）
    p = predict(model, CropDS(va, "ism", job["size"], False), pos_idx)
    st["ism_val"] = metrics([int(y in pos_idx) for _, y in va], p)
    # 跨場地驗證：我們整個訓練集的 IR 模組（沒訓練過），逐官方折報告
    st["ours"] = {}; scores = {}
    for k in range(4):
        va2 = modules_of(split_names(f"of{k}", "val"), "IR_", 2)
        p2 = predict(model, CropDS(va2, "ir", job["size"], False), pos_idx)
        st["ours"][f"of{k}"] = metrics([it[3] for it in va2], p2)
        scores.update({f"{n}#{i}": round(float(v), 5) for (n, i, _, _), v in zip(va2, p2)})
        log("熱點跨場地", f"of{k}", st["ours"][f"of{k}"]); save()
    json.dump(scores, open(f"{out}/hot_scores_train_ir.json", "w"))
    json.dump({"classes": classes, "pos": job["pos"], "size": job["size"], "backbone": bb}, open(f"{out}/hot_meta.json", "w"))
    path = f"{out}/hot_{bb.split('/')[-1]}_ism.pt"; save_model(model, path)
    st["weights"] = path; st["train_done"] = True; save()
    import shutil; shutil.rmtree(ism, ignore_errors=True)

if __name__ == "__main__":
    job = json.loads(sys.argv[1]); name = job["name"]; run = job["run_dir"]; os.makedirs(run, exist_ok=True)
    STATE = f"{run}/state.json"
    st = json.load(open(STATE)) if os.path.exists(STATE) else {}
    if st.get("bs"):
        job["bs"] = st["bs"]
    json.dump(job, open(f"{run}/job.json", "w"), indent=1)
    DEV = job["device"]
    sys.path.insert(0, job["tools"])
    if not st.get("train_done"):
        {"yolo": train_yolo, "cls_crack": train_cls_crack, "cls_hot": train_cls_hot}[job["kind"]]()
    log("訓練完成", st.get("weights"))
    if job["kind"] == "yolo":  # 分類器的測試集推論在本機（要用最終管線的模組框）
        infer_yolo(job["sets"])
    st["infer_done"] = True; save(); log("全部完成")
"""
open(f"{WORK}/worker.py", "w").write(WORKER_SRC)
'''

SCHED = r'''# ===== 排程：每張 GPU 一條佇列並行，時間到就停（ultralytics 每個 epoch 存 last.pt，下一版接著做） =====
import threading
procs = {}

def job_spec(name, gpu):
    j = dict(JOBS[name]); j["name"] = name; j["run_dir"] = f"{RUNS}/{name}"
    root = f"{DS}/{j['split']}"; j["data"] = f"{root}/data.yaml"; j["data_root"] = root
    j["hyp"] = YOLO_HYP; j["names"] = NAMES; j["tools"] = f"{DATA}/tools"; j["pool"] = DATA
    j["sets"] = infer_sets(j) if j["kind"] == "yolo" else {}
    j["device"] = "cpu" if SMOKE and N_GPU == 0 else "0"
    j["workers"] = 0 if SMOKE else 2
    return j

def run_queue(gpu, queue):
    for name in queue:
        if progress(f"{RUNS}/{name}")[0]:
            print(f"[GPU{gpu}] {name} 已完成，跳過", flush=True); continue
        if time.time() > DEADLINE - min(600, 0.1 * SESSION_HOURS * 3600):
            print(f"[GPU{gpu}] 時間不夠開始 {name}", flush=True); return
        os.makedirs(f"{RUNS}/{name}", exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1",
                   PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        logf = open(f"{RUNS}/{name}/log.txt", "a")
        p = subprocess.Popen([sys.executable, f"{WORK}/worker.py", json.dumps(job_spec(name, gpu))],
                             stdout=logf, stderr=subprocess.STDOUT, env=env, cwd=f"{RUNS}/{name}")
        procs[name] = p
        while p.poll() is None and time.time() < DEADLINE:
            time.sleep(20)
        if p.poll() is None:
            p.terminate()
            try: p.wait(120)
            except subprocess.TimeoutExpired: p.kill()
            print(f"[GPU{gpu}] {name} 時間到，已停止（下一版會接著做）", flush=True); return
        print(f"[GPU{gpu}] {name} 結束，代碼 {p.returncode}", flush=True)
        if p.returncode != 0:
            print(open(f"{RUNS}/{name}/log.txt").read()[-3000:], flush=True)

def monitor():
    while any(t.is_alive() for t in threads):
        time.sleep(60 if SMOKE else 900)
        lines = []
        for name in procs:
            s = json.load(open(f"{RUNS}/{name}/state.json")) if os.path.exists(f"{RUNS}/{name}/state.json") else {}
            extra = s.get("report") or s.get("ours") or ""
            lines.append(f"  {name}: epoch {s.get('epoch', '-')}/{s.get('epochs', '-')} 訓練完成={s.get('train_done', False)} {extra}")
        print(f"[{(time.time() - T0) / 3600:.1f} h]\n" + "\n".join(lines), flush=True)

threads = [threading.Thread(target=run_queue, args=(g, q)) for g, q in GPU_QUEUES.items()]
for t in threads: t.start()
mon = threading.Thread(target=monitor); mon.start()
for t in threads: t.join()
mon.join()
print(f"本次結束，用了 {(time.time() - T0) / 3600:.2f} 小時")
'''

SUMMARY = r'''# ===== 收尾：刪掉不需要的大檔，列出進度 =====
for d in glob.glob(f"{RUNS}/*"):
    for p in glob.glob(f"{d}/yolo/weights/epoch*.pt"):
        os.remove(p)
for name in JOBS:
    sp = f"{RUNS}/{name}/state.json"
    if os.path.exists(sp):
        s = json.load(open(sp))
        print(name, progress(f"{RUNS}/{name}"), {k: s[k] for k in ("cv_ap", "best_backbone", "report", "ism_val", "ours") if k in s})
    else:
        print(name, "未開始")
print("輸出大小：", subprocess.run(["du", "-sh", RUNS], capture_output=True, text=True).stdout)
'''


def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


nb = {
    "cells": [cell(MD_INTRO, "markdown"), cell(CONFIG), cell(SETUP), cell(RESTORE), cell(DATASETS),
              cell(WORKER), cell(SCHED), cell(SUMMARY)],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"},
                 "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}},
    "nbformat": 4, "nbformat_minor": 5,
}
with open(os.path.join(HERE, "pv_train.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("→ kaggle/pv_train.ipynb")
