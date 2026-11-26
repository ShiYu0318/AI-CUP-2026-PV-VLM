"""產生 kaggle/pv_train.ipynb（docs/12）。改 notebook 請改這支再重跑：

    .venv-repro/bin/python kaggle/make_notebook.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

MD_INTRO = r"""# AI CUP 2026 PV：大模型訓練（Kaggle 2×T4）

**做什麼**：兩張 T4 各跑一條工作佇列（不用 DDP，兩個獨立行程），訓練完自動對測試集與官方 4 折驗證集推論，
輸出與本機管線（`scripts/run_pipeline.py`）**同格式**的預測檔，帶回本機用 `scripts/kaggle_import.py` 匯入。

| 工作 | 模型 | 資料 | 解析度 | epoch |
|---|---|---|---:|---:|
| `yolo_all` | YOLO26x-seg（最大的 YOLO26） | 全部 2092 張 | 1024 | 100 |
| `rfdetr_all` | RF-DETR-Seg 2XL（DINOv2 骨幹直接微調；OOM 自動退到 XL） | 全部 | 768 | 40 |
| `yolo_of0`～`yolo_of3`（預設不排） | YOLO26x-seg | 官方 12 組 4 折 | 1024 | 100 |

推論：YOLO＝第一輪 1024 ＋ 依模組大小放大（最大 3072，多尺度）；RF-DETR＝整張 ＋ 依模組大小切塊（SAHI 式，只留中心在塊內核心區的物件）。
四邊形兩種（DP `quad`、直線擬合 `linefit`），與本機 S083／S088 的 panel 混合一致。

**怎麼用**
1. 上傳資料集：本機跑 `scripts/kaggle_pack.py` 產生 `cache/kaggle/pv-vlm-data.zip` → Kaggle「New Dataset」上傳。
2. 這本 notebook：右側 **Accelerator = GPU T4 ×2**、**Internet = On**（要下載 YOLO26x 與 RF-DETR 預訓練權重）、Add Input 加上剛才的資料集。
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
    "rfdetr_all": dict(kind="rfdetr", split="all", model=["RFDETRSeg2XLarge", "RFDETRSegXLarge", "RFDETRSegLarge"],
                       epochs=40, batch=2, accum=8),
    **{f"yolo_of{k}": dict(kind="yolo", split=f"of{k}", model="yolo26x-seg.pt", imgsz=1024, epochs=100, batch=[4, 2])
       for k in range(4)},
}
# 每張 GPU 一條佇列，依序做；做完的（含上一版輸出裡做完的）自動跳過
# 官方 4 折（yolo_of0～3）只用於離線評估與集成；配額有限（每週 30 小時）時不排，需要時加回佇列
GPU_QUEUES = {0: ["yolo_all"],
              1: ["rfdetr_all"]}

if SMOKE:  # 本機：最小模型、1 個 epoch、幾張影像
    for j in JOBS.values():
        j.update(epochs=1, batch=[2] if j["kind"] == "yolo" else 1, accum=1)
        j["model"] = (os.environ.get("PV_SMOKE_YOLO", "yolo26n-seg.pt") if j["kind"] == "yolo" else ["RFDETRSegNano"])
        if j["kind"] == "yolo":
            j["imgsz"] = 320
    YOLO_HYP.update(cache=False, workers=0)
    GPU_QUEUES = {0: ["yolo_all", "yolo_of0"], 1: ["rfdetr_all"]}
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
                    "ultralytics==8.4.174", "rfdetr[train]==1.12.1"], check=True)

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

DATASETS = r'''# ===== 每個切分建一個 YOLO 資料夾（symlink 到影像池；ultralytics 與 RF-DETR 都吃這個格式） =====
DS = f"{WORK}/ds" if SMOKE else "/tmp/pv_ds"  # 不放 /kaggle/working：symlink 指向的影像不能被當成輸出存檔；路徑每次相同，續訓才找得到
NAMES = ["solar_panel", "crack", "hotspot"]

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

# ---------------- RF-DETR ----------------
def rf_class(n):
    import rfdetr; return getattr(rfdetr, n)

def train_rfdetr():
    import torch
    out = f"{run}/rf"; os.makedirs(out, exist_ok=True)
    models = job["model"][job["model"].index(st["model"]):] if st.get("model") else job["model"]
    for mn in models:
        st["model"] = mn; save()
        last = sorted(glob.glob(f"{out}/**/last.ckpt", recursive=True))
        try:
            m = rf_class(mn)()
            m.train(dataset_dir=job["data_root"], dataset_file="yolo", epochs=job["epochs"],
                    batch_size=job["batch"], grad_accum_steps=job["accum"], output_dir=out,
                    resume=last[0] if last else None, device="cuda" if DEV != "cpu" else "cpu",
                    checkpoint_interval=5, tensorboard=False, progress_bar=None, num_workers=2,
                    early_stopping=False, class_names=job["names"])
            break
        except Exception as e:  # noqa: BLE001  PTL 可能把 OOM 包成一般例外
            if "out of memory" not in str(e).lower():
                raise
            log(f"{mn} OOM → 換下一個較小的模型")
            import shutil; shutil.rmtree(out); os.makedirs(out); torch.cuda.empty_cache()
    best = glob.glob(f"{out}/**/checkpoint_best_total.pth", recursive=True)
    st["weights"] = best[0]; st["train_done"] = True; save()

def rf_dets(model, img, thr=0.05):
    from PIL import Image
    det = model.predict(Image.fromarray(img[..., ::-1]), threshold=thr)
    out = []
    if det.mask is None:
        return out
    import cv2
    for mk, c, k in zip(det.mask, det.confidence, det.class_id):
        if int(k) >= len(job["names"]):  # DETR 的「無物件」類別
            continue
        cs, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            continue
        poly = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
        out.append((poly, float(c), int(k)))
    return out

def infer_rfdetr(sets):
    import cv2
    import rfdetr
    model = rfdetr.RFDETR.from_checkpoint(st["weights"], trust_checkpoint=True)  # 自己訓練的 checkpoint
    res = int(model.model_config.resolution)
    # 目標模組邊長（模型輸入上的像素）：訓練集各影像 GT 模組中位邊長的中位數，EO／IR 分開
    tgt = {}
    for mod in ("EO", "IR"):
        meds = []
        for p in glob.glob(f"{job['data_root']}/labels/train/{mod}_*.txt"):
            sides = []
            for line in open(p):
                v = np.array(line.split()[1:], np.float32).reshape(-1, 2)
                if len(v) >= 3:
                    sides.append(np.sqrt(abs(cv2.contourArea(v))) * res)
            if sides:
                meds.append(np.median(sides))
        tgt[mod] = float(np.median(meds)) if meds else 100.0
    st["target_side"] = tgt; save(); log("目標模組邊長", tgt)
    def rec(poly, c, k, shape):
        q = yp.SHAPES[shape](poly)
        return None if q is None else {"q": np.round(q, 2).tolist(), "c": round(c, 4), "k": k}
    for s, g in sets.items():
        files = sorted(glob.glob(g))
        for shape in ("quad", "linefit"):
            d = f"{run}/preds/{s}/{shape}"; os.makedirs(d, exist_ok=True)
            if os.path.exists(f"{d}/pred_ad.json"):
                continue
            first, ad = {}, {}
            for f in files:
                img = cv2.imread(f); H, W = img.shape[:2]
                dets = rf_dets(model, img)
                first[os.path.abspath(f)] = [r for r in (rec(p, c, k, shape) for p, c, k in dets) if r]
                # 依模組大小切塊（SAHI 式）：模組在模型輸入上的邊長回到訓練時的大小
                big = [p for p, c, k in dets if c >= 0.5]
                side = np.median([np.sqrt(cv2.contourArea(p) * (res / W) * (res / H)) for p in big]) if big else 0
                mod = "IR" if "/IR/" in f or os.path.basename(f).startswith("IR_") else "EO"
                fct = min(4.0, max(1.0, tgt[mod] / side)) if side > 0 else 1.0
                if fct < 1.3:
                    ad[os.path.abspath(f)] = first[os.path.abspath(f)]; continue
                tw, th = W / fct, H / fct; ov = 0.3
                xs = np.unique(np.round(np.linspace(0, W - tw, int(np.ceil((W - tw) / (tw * (1 - ov)))) + 1)).astype(int))
                ys = np.unique(np.round(np.linspace(0, H - th, int(np.ceil((H - th) / (th * (1 - ov)))) + 1)).astype(int))
                keep = []
                for y0 in ys:
                    for x0 in xs:
                        x1, y1 = int(round(x0 + tw)), int(round(y0 + th))
                        # 核心區：塊內扣掉一半重疊；貼影像邊界的一側不扣
                        cx0 = x0 + (0 if x0 == 0 else tw * ov / 2); cx1 = x1 - (0 if x1 >= W else tw * ov / 2)
                        cy0 = y0 + (0 if y0 == 0 else th * ov / 2); cy1 = y1 - (0 if y1 >= H else th * ov / 2)
                        for p, c, k in rf_dets(model, img[y0:y1, x0:x1]):
                            p = p + np.array([x0, y0], np.float32); cx, cy = p.mean(0)
                            if cx0 <= cx < cx1 and cy0 <= cy < cy1:
                                keep.append((p, c, k))
                ad[os.path.abspath(f)] = [r for r in (rec(p, c, k, shape) for p, c, k in keep) if r]
            json.dump(first, open(f"{d}/pred768.json", "w")); json.dump(ad, open(f"{d}/pred_ad.json", "w"))
            log("推論完成", s, shape, len(files), "張")

if __name__ == "__main__":
    job = json.loads(sys.argv[1]); name = job["name"]; run = job["run_dir"]; os.makedirs(run, exist_ok=True)
    STATE = f"{run}/state.json"
    st = json.load(open(STATE)) if os.path.exists(STATE) else {}
    json.dump(job, open(f"{run}/job.json", "w"), indent=1)
    DEV = job["device"]
    sys.path.insert(0, job["tools"])
    import yolo_predict as yp  # 與本機管線同一支：四邊形轉換、依模組大小放大
    if not st.get("train_done"):
        (train_yolo if job["kind"] == "yolo" else train_rfdetr)()
    log("訓練完成", st.get("weights"))
    (infer_yolo if job["kind"] == "yolo" else infer_rfdetr)(job["sets"])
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
    j["hyp"] = YOLO_HYP; j["names"] = NAMES; j["tools"] = f"{DATA}/tools"; j["sets"] = infer_sets(j)
    j["device"] = "cpu" if SMOKE and N_GPU == 0 else "0"
    return j

def run_queue(gpu, queue):
    for name in queue:
        if progress(f"{RUNS}/{name}")[0]:
            print(f"[GPU{gpu}] {name} 已完成，跳過", flush=True); continue
        if time.time() > DEADLINE - min(600, 0.1 * SESSION_HOURS * 3600):
            print(f"[GPU{gpu}] 時間不夠開始 {name}", flush=True); return
        os.makedirs(f"{RUNS}/{name}", exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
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
            lines.append(f"  {name}: epoch {s.get('epoch', '-')}/{s.get('epochs', '-')} 訓練完成={s.get('train_done', False)}")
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
    for p in glob.glob(f"{d}/rf/**/checkpoint*.pth", recursive=True):  # RF-DETR：只留 best_total 與 last.ckpt
        if not p.endswith("checkpoint_best_total.pth"):
            os.remove(p)
for name in JOBS:
    print(name, progress(f"{RUNS}/{name}") if os.path.exists(f"{RUNS}/{name}") else "未開始")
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
