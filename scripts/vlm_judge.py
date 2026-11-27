"""VLM 零樣本熱點評審（本機版；與 kaggle/vlm_judge.ipynb 同一段提示詞與計分，RESULTS.md §15.98）。

    kvenv/bin/python scripts/vlm_judge.py --data cache/kaggle/pv-vlm-crops/vlmdata --model Qwen/Qwen3-VL-4B-Instruct \\
        --out cache/vlm/qwen3vl4b_scores.json

輸入 `scripts/vlm_crops.py` 的裁切圖（模組 3×3 鄰域、中間綠框）；取最後一個位置 "Yes"／"No" token 的 softmax 當 P(Yes)。
需要 transformers ≥ 4.57（Qwen3-VL）；.venv-repro 是 5.0 → 用另一個環境執行。中斷後重跑會接著算。
"""
import argparse
import json
import os
import time

import torch
from PIL import Image

PROMPT = ("This is a thermal infrared image of solar panel modules shown in false color: brighter, whiter and more "
          "yellow means hotter; darker purple means cooler. Look only at the module outlined in green. Does that module "
          "have a localized hot spot - a small area (one cell or a few cells, or a bright spot) that is clearly hotter "
          "than the rest of the same module and than the same position on the neighboring modules? Ignore warm spots "
          "that appear at the same position on every module (junction boxes), soft reflections that span several "
          "modules, and modules that are uniformly warmer. Answer with only Yes or No.")


def export(a):
    """VLM 分數 → 管線快取 {影像 key: {模組編號: {"p": P(Yes), "h": 模組座標雜湊}}}（只含 test）。"""
    import sys

    sys.path.insert(0, "src")
    from pvvlm.modules import poly_hash

    index = json.load(open(os.path.join(a.data, "index.json")))
    scores = json.load(open(a.out))
    sub = json.load(open(f"submissions/{a.sub}.json"))
    out = {}
    for cid, m in index.items():
        if m["set"] == "test" and scores.get(cid) is not None:
            out.setdefault(m["key"], {})[str(m["idx"])] = {"p": scores[cid], "h": poly_hash(sub[m["key"]][m["idx"]]["points"])}
    json.dump(out, open(a.export, "w"))
    print(f"→ {a.export}：{sum(len(v) for v in out.values())} 片模組")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", default=None, help="只把 --out 的分數轉成管線快取（搭配 --sub）")
    ap.add_argument("--sub", default="s096")
    ap.add_argument("--data", default="cache/kaggle/pv-vlm-crops/vlmdata")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--out", default="cache/vlm/qwen3vl4b_scores.json")
    ap.add_argument("--set", default="all", choices=["all", "train", "test"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.export:
        return export(a)
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.float16 if dev != "cpu" else torch.float32
    model = Qwen3VLForConditionalGeneration.from_pretrained(a.model, dtype=dtype, attn_implementation="sdpa").to(dev).eval()
    proc = AutoProcessor.from_pretrained(a.model)
    tok = proc.tokenizer
    yes = [tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", " Yes")]
    no = [tok.encode(w, add_special_tokens=False)[0] for w in ("No", " No")]
    index = json.load(open(os.path.join(a.data, "index.json")))
    ids = sorted(i for i in index if a.set == "all" or index[i]["set"] == a.set)
    ids = sorted(ids, key=lambda i: index[i]["set"] != "train")  # 先算有真值的訓練驗證集
    if a.limit:
        ids = ids[:a.limit]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    t0 = time.time()
    for n, cid in enumerate(ids):
        if cid in res:
            continue
        img = Image.open(os.path.join(a.data, "crops", f"{cid}.jpg")).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": PROMPT}]}]
        inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                       return_tensors="pt").to(dev)
        with torch.no_grad():
            logit = model(**inp).logits[0, -1].float()
        res[cid] = None if not torch.isfinite(logit).all() else \
            round(float(torch.sigmoid(torch.logsumexp(logit[yes], 0) - torch.logsumexp(logit[no], 0))), 5)
        if n % 100 == 0:
            json.dump(res, open(a.out, "w"))
            print(f"{n}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
    json.dump(res, open(a.out, "w"))
    print("完成", len(res))


if __name__ == "__main__":
    main()
