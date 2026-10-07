"""環境等價性檢查：同一份程式碼在兩個環境下，數字是否**逐位元相同**。

    <env>/bin/python scripts/envcheck.py --out cache/envcheck_<name>.json

為什麼（RESULTS.md §15.7）
--------------------------
舊的 `.venv` 開了 `--system-site-packages`，所有核心套件其實來自全機共用的
`~/Library/Python/3.13`——任何其他專案升級套件，這個專案的結果就可能靜靜改變。
新的 `.venv-repro` 是隔離的、版本釘死的。要改用它，必須先證明
**它算出來的數字與帳本裡的數字一模一樣**——否則帳本綁在一個無法重建的環境上。

比對兩件事：
1. gate 評測（小型設定，涵蓋切分、計數器、精修器、GBDT、crop CNN、門檻、模板根因）
2. 真 BERTScore（論文會用到，走 transformers / tokenizers，gate 的代理分不會碰到它）
"""
from __future__ import annotations

# ⚠️ 必須早於 numpy / torch / cv2（RESULTS.md §14.26）
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse
import json
import os
import subprocess
import sys


def bert_pairs(root, n=40):
    from pvvlm.dataset import list_indices, load_split

    idx = list_indices(root)
    S = load_split(root, idx)
    rs = [s.reason for i in idx for m in ("EO", "IR") for s in S[(i, m)].shapes
          if getattr(s, "reason", None)]
    rs = rs[: n + 1]
    return rs[:-1], rs[1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/train_set")
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", default="count_rows_rel_L3")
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

    # 1) gate 評測（小型設定）
    ev = os.path.join("cache", os.path.basename(args.out).replace(".json", "_eval.json"))
    subprocess.run([sys.executable, "scripts/evaluate.py", "--variant", args.variant,
                    "--folds", "2", "--limit", "200", "--no-log", "--json", ev,
                    "--root", args.root], check=True, stdout=subprocess.DEVNULL)
    with open(ev, encoding="utf-8") as f:
        e = json.load(f)
    out["eval"] = {"per_protocol": e["per_protocol"],
                   "per_class_protocol_a": e["per_class_protocol_a"],
                   "family_mean_total": e["family_mean_total"]}

    # 2) 真 BERTScore
    from pvvlm.text_score import BertScorer

    h, r = bert_pairs(args.root)
    out["bert"] = BertScorer().score(h, r)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"已寫出 {args.out}：BERTScore {len(out['bert'])} 組、整族 {e['family_mean_total']:.6f}")


if __name__ == "__main__":
    main()
