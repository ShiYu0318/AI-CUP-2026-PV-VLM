"""環境等價性檢查：同一份程式碼在兩個環境下，數字是否**逐位元相同**。

    <env>/bin/python scripts/envcheck.py --out cache/envcheck_<name>.json

為什麼（RESULTS.md §15.7）
--------------------------
舊的 `.venv` 開了 `--system-site-packages`，所有核心套件其實來自全機共用的
`~/Library/Python/3.13`——任何其他專案升級套件，這個專案的結果就可能靜靜改變。
新的 `.venv-repro` 是隔離的、版本釘死的。要改用它，必須先證明
**它算出來的數字與帳本裡的數字一模一樣**——否則帳本綁在一個無法重建的環境上。

比對三件事：
1. DINOv2 特徵（S043 熱點來源之一；走 torch / transformers / cv2）
2. 官方評分（`official_score`；走 shapely）：標註框加上固定位移當作預測
3. 真 BERTScore（官方文字分的尺；走 transformers / tokenizers）
"""
from __future__ import annotations

# ⚠️ 必須早於 numpy / torch / cv2（RESULTS.md §14.26）
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse
import json
import sys


def bert_pairs(root, n=40):
    from pvvlm.dataset import list_indices, load_split

    idx = list_indices(root)
    S = load_split(root, idx)
    rs = [s.reason for i in idx for m in ("EO", "IR") for s in S[(i, m)].shapes
          if getattr(s, "reason", None)]
    rs = rs[: n + 1]
    return rs[:-1], rs[1:]


def dino_feats(root, n=4):
    from pvvlm.dataset import image_path, list_indices, load_split
    from pvvlm.dino import DinoEmbedder, read_rgb

    idx = list_indices(root)[:n]
    S = load_split(root, idx)
    emb = DinoEmbedder()
    out = []
    for i in idx:
        for m in ("EO", "IR"):
            quads = [s.points for s in S[(i, m)].shapes][:8]
            if quads:
                F = emb.embed(read_rgb(image_path(root, i, m)), quads, context=True)
                out.append([float(x) for x in F.sum(1)])
    return out


def score_check(root, n=40):
    from pvvlm.dataset import list_indices, load_split
    from pvvlm.official_score import evaluate

    idx = list_indices(root)[:n]
    S = load_split(root, idx)
    gt = {k: [{"label": s.label, "points": s.points} for s in v.shapes] for k, v in S.items()}
    pred = {k: [{"label": o["label"], "points": [[x + 3.0, y + 2.0] for x, y in o["points"]]} for o in v]
            for k, v in gt.items()}
    r = evaluate(gt, pred)
    return {"F1_TIoU": r["F1_TIoU"], "per_class": {c: v["F1"] for c, v in r["per_class"].items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/train_set")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    pvvlm.repro.pin_runtime()

    import cv2
    import numpy as np
    import sklearn
    import torch
    import transformers

    out = {"python": sys.version.split()[0], "numpy": np.__version__, "cv2": cv2.__version__,
           "torch": torch.__version__, "sklearn": sklearn.__version__,
           "transformers": transformers.__version__, "executable": sys.executable,
           "numpy_path": np.__file__}

    out["dino"] = dino_feats(args.root)
    out["score"] = score_check(args.root)

    # 真 BERTScore
    from pvvlm.text_score import BertScorer

    h, r = bert_pairs(args.root)
    out["bert"] = BertScorer().score(h, r)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"已寫出 {args.out}：DINOv2 {len(out['dino'])} 張、F1_TIoU {out['score']['F1_TIoU']:.6f}、"
          f"BERTScore {len(out['bert'])} 組")


if __name__ == "__main__":
    main()
