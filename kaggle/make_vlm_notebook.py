"""產生 kaggle/vlm_judge.ipynb：Qwen3-VL 零樣本評審模組鄰域裁切圖（RESULTS.md §15.98）。

    .venv-repro/bin/python kaggle/make_vlm_notebook.py

資料集：scripts/vlm_crops.py 產生的 cache/kaggle/pv-vlm-crops.zip（vlmdata/index.json ＋ crops/）。
兩張 T4 各載入一份 Qwen3-VL-4B-Instruct（fp16、sdpa），各算一半；每張圖取最後一個位置 "Yes"／"No" 兩個 token 的 softmax。
輸出 vlm_scores.json：{crop id: P(Yes)}，並在訓練驗證集（有真值）上印逐群組 AUC 與合併 AP（與去樣板分數並列）。
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

MD = r"""# AI CUP 2026 PV：VLM 零樣本熱點評審（Kaggle 2×T4）

- 模型：`Qwen/Qwen3-VL-4B-Instruct`（Apache-2.0，不用申請），fp16、每張 T4 一份。
- 輸入：`scripts/vlm_crops.py` 產生的模組 3×3 鄰域裁切圖（中間那片綠框）；問「綠框那片有沒有局部熱點」，取 P(Yes)。
- 驗證：訓練 IR（轉 inferno 假色）有真值的 4325 張 → 逐群組 AUC、合併 AP，與去樣板分數並列。測試集 5000 張只推論。

**步驟**：資料集上傳 `pv-vlm-crops.zip` → New Notebook → Import 這本 → Accelerator **GPU T4 x2**、Internet **On** → Add Input 資料集 → Save & Run All (Commit)。
約 1～1.5 小時。完成後下載輸出（`vlm_scores.json`、`report.json`）。
"""

CODE_SETUP = r'''import glob, json, os, subprocess, sys, time
SMOKE = os.environ.get("PV_SMOKE") == "1"
WORK = os.environ.get("PV_WORK", "/kaggle/working")
MODEL = os.environ.get("PV_VLM_MODEL", "Qwen/Qwen3-VL-4B-Instruct")
cands = glob.glob(os.environ.get("PV_DATA_GLOB", "/kaggle/input/**/vlmdata/index.json"), recursive=True)
assert cands, "找不到資料集：Add Input 加上 pv-vlm-crops（內含 vlmdata/index.json）"
DATA = os.path.dirname(cands[0])
index = json.load(open(cands[0]))
ids = sorted(index)
if SMOKE:
    ids = [i for i in ids if index[i]["set"] == "train"][:6] + [i for i in ids if index[i]["set"] == "test"][:2]
import torch
N_GPU = max(1, torch.cuda.device_count())
print("GPU：", torch.cuda.device_count(), "；模型：", MODEL, "；裁切圖：", len(ids))
'''

CODE_WORKER = r'''WORKER = r"""
import json, os, sys, time
import torch
from PIL import Image

PROMPT = ("This is a thermal infrared image of solar panel modules shown in false color: brighter, whiter and more "
          "yellow means hotter; darker purple means cooler. Look only at the module outlined in green. Does that module "
          "have a localized hot spot - a small area (one cell or a few cells, or a bright spot) that is clearly hotter "
          "than the rest of the same module and than the same position on the neighboring modules? Ignore warm spots "
          "that appear at the same position on every module (junction boxes), soft reflections that span several "
          "modules, and modules that are uniformly warmer. Answer with only Yes or No.")

def main():
    data, out, model_name, ids = sys.argv[1], sys.argv[2], sys.argv[3], json.loads(open(sys.argv[4]).read())
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_name, dtype=dtype, attn_implementation="sdpa").to(dev).eval()
    proc = AutoProcessor.from_pretrained(model_name)
    tok = proc.tokenizer
    yes = [tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", " Yes")]
    no = [tok.encode(w, add_special_tokens=False)[0] for w in ("No", " No")]
    res = json.load(open(out)) if os.path.exists(out) else {}
    t0 = time.time()
    for n, cid in enumerate(ids):
        if cid in res:
            continue
        img = Image.open(f"{data}/crops/{cid}.jpg").convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": PROMPT}]}]
        inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                       return_tensors="pt").to(dev)
        with torch.no_grad():
            logit = model(**inp).logits[0, -1].float()
        if not torch.isfinite(logit).all():
            res[cid] = None
        else:
            ly = torch.logsumexp(logit[yes], 0); ln = torch.logsumexp(logit[no], 0)
            res[cid] = round(float(torch.sigmoid(ly - ln)), 5)
        if n % 200 == 0:
            json.dump(res, open(out, "w"))
            print(f"{n}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
    json.dump(res, open(out, "w"))
    print("完成", len(res), flush=True)

if __name__ == "__main__":
    main()
"""
open(f"{WORK}/vlm_worker.py", "w").write(WORKER)
'''

CODE_RUN = r'''# 兩張 GPU 各算一半（交錯分配，讓 train／test 平均分到兩邊）；中斷後重跑會從已算的接著做
parts = [ids[g::N_GPU] for g in range(N_GPU)]
procs = []
for g, part in enumerate(parts):
    json.dump(part, open(f"{WORK}/ids_{g}.json", "w"))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUNBUFFERED="1")
    log = open(f"{WORK}/vlm_log_{g}.txt", "a")
    procs.append(subprocess.Popen([sys.executable, f"{WORK}/vlm_worker.py", DATA, f"{WORK}/scores_{g}.json", MODEL,
                                   f"{WORK}/ids_{g}.json"], stdout=log, stderr=subprocess.STDOUT, env=env))
while any(p.poll() is None for p in procs):
    time.sleep(30 if SMOKE else 300)
    for g in range(N_GPU):
        print(f"GPU{g}:", open(f"{WORK}/vlm_log_{g}.txt").read().strip().splitlines()[-1:], flush=True)
for g, p in enumerate(procs):
    print(f"GPU{g} 結束，代碼 {p.returncode}")
    if p.returncode != 0:
        print(open(f"{WORK}/vlm_log_{g}.txt").read()[-3000:])
'''

CODE_REPORT = r'''# 合併、在訓練驗證集上量 AUC／AP（與去樣板分數並列）
import numpy as np
scores = {}
for g in range(N_GPU):
    if os.path.exists(f"{WORK}/scores_{g}.json"):
        scores.update(json.load(open(f"{WORK}/scores_{g}.json")))
json.dump(scores, open(f"{WORK}/vlm_scores.json", "w"))

def auc(y, p):
    y = np.asarray(y); p = np.asarray(p, float)
    if y.min() == y.max():
        return None
    r = np.argsort(np.argsort(p)) + 1.0
    return float((r[y == 1].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (len(y) - y.sum())))

def ap(y, p):
    y = np.asarray(y); o = np.argsort(-np.asarray(p, float)); ys = y[o]
    return float((np.cumsum(ys) / np.arange(1, len(ys) + 1))[ys == 1].mean()) if ys.sum() else None

tr = [(index[i], scores[i]) for i in scores if index[i]["set"] == "train" and scores[i] is not None]
rep = {"n_scored": len(scores), "n_nan": sum(v is None for v in scores.values()), "groups": {}}
if tr:
    y = np.array([m["label"] for m, _ in tr]); s = np.array([v for _, v in tr]); t = np.array([m["tmpl"] for m, _ in tr])
    g = np.array([m["group"] for m, _ in tr])
    for gg in sorted(set(g)):
        m = g == gg
        rep["groups"][gg] = {"hot": int(y[m].sum()), "n": int(m.sum()), "vlm_auc": auc(y[m], s[m]), "tmpl_auc": auc(y[m], t[m])}
    rep["pooled"] = {"vlm_auc": auc(y, s), "vlm_ap": ap(y, s), "tmpl_auc": auc(y, t), "tmpl_ap": ap(y, t)}
json.dump(rep, open(f"{WORK}/report.json", "w"), indent=1)
print(json.dumps(rep, indent=1, ensure_ascii=False))
'''


def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


nb = {"cells": [cell(MD, "markdown"), cell(CODE_SETUP), cell(CODE_WORKER), cell(CODE_RUN), cell(CODE_REPORT)],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"},
                   "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}},
      "nbformat": 4, "nbformat_minor": 5}
with open(os.path.join(HERE, "vlm_judge.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("→ kaggle/vlm_judge.ipynb")
