"""產生提交檔，並用官方 `make_submission.py` 做格式驗證。

    .venv/bin/python scripts/predict.py --check                       # 先確認依賴齊不齊
    .venv/bin/python scripts/predict.py --test-dir test_set --out submission.json

⚠️ 提交格式沒有 confidence 欄位
------------------------------
官方原文：「所有送出的框都計入 Precision 分母，濫送低信心框會拉低分數。」
所以門檻決策必須在這裡做完，而且**只能用離線基準選門檻，不能用 Leaderboard 試**。

⚠️ 空 reason 該筆文字分記 0
--------------------------
`make_submission.py` 的檢查會提醒有幾個異常的 reason 是空的。
本管線對每個異常一定會填一句（最差也是先驗模板），因為
「填一句先驗句」的期望分數是 0.756，「留空」是 0。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from collections import defaultdict

from pvvlm.dataset import list_indices
from pvvlm.pipeline import Pipeline
from pvvlm.variants import VARIANTS


def load_test_keys(test_dir):
    """讀 test_images.csv，回傳提交檔的 key 清單（原字串，不可改）。"""
    p = os.path.join(test_dir, "test_images.csv")
    if not os.path.exists(p):
        sys.exit(f"找不到 {p}（測試集 2026-09-30 才開放）")
    with open(p, encoding="utf-8") as f:
        return [r["filename"] for r in csv.DictReader(f)]


def parse_key(key):
    """'test/EO/image/test_001.jpg' → ('EO', 'test_001')。"""
    parts = key.replace("\\", "/").split("/")
    modality = next((p for p in parts if p in ("EO", "IR")), None)
    stem = os.path.splitext(parts[-1])[0]
    return modality, stem


def check_env():
    ok = True
    for mod in ("cv2", "numpy"):
        try:
            __import__(mod)
            print(f"  ✓ {mod}")
        except ImportError:
            print(f"  ✗ {mod} 缺少")
            ok = False
    try:
        import pvvlm.scoring  # noqa: F401

        print("  ✓ pvvlm（editable 安裝）")
    except ImportError:
        print("  ✗ pvvlm 沒裝：.venv/bin/pip install -e '.[dev]'")
        ok = False
    print("  ✓ 可用變體：" + ", ".join(sorted(VARIANTS)))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只檢查依賴，不跑推論")
    ap.add_argument("--test-dir", default="test_set")
    ap.add_argument("--train-root", default="train_set", help="模板庫從這裡建")
    ap.add_argument("--variant", default="classic_L3", choices=sorted(VARIANTS))
    ap.add_argument("--out", default="submission.json")
    args = ap.parse_args()

    if args.check:
        sys.exit(0 if check_env() else 1)

    keys = load_test_keys(args.test_dir)
    print(f"測試影像 {len(keys)} 張")

    pipe: Pipeline = VARIANTS[args.variant](
        root=args.train_root, train_indices=set(list_indices(args.train_root))
    )

    # 依 stem 把 EO/IR 配成一對，才能走跨模態規則
    by_stem = defaultdict(dict)
    for k in keys:
        m, stem = parse_key(k)
        if m:
            by_stem[stem][m] = k

    sub = {}
    for stem, mods in sorted(by_stem.items()):
        paths = {m: os.path.join(args.test_dir, k) for m, k in mods.items()}
        if "EO" in paths and "IR" in paths:
            eo, ir = pipe.predict_pair(paths["EO"], paths["IR"])
            out = {"EO": eo, "IR": ir}
        else:
            # ⚠️ 測試集若不再同 index 配對，這裡自動降級到單模態（L1）
            out = {m: pipe.predict_image(p, m) for m, p in paths.items()}
        for m, k in mods.items():
            sub[k] = [
                {"label": p.label, "points": [[float(x), float(y)] for x, y in p.points],
                 **({"reason": p.reason} if p.reason else {})}
                for p in out[m]
            ]

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False)
    n_obj = sum(len(v) for v in sub.values())
    n_an = sum(1 for v in sub.values() for o in v if o["label"] in ("hotspot", "crack"))
    print(f"已寫出 {args.out}：{len(sub)} 張圖、{n_obj} 個物件（異常 {n_an}）"
          f"、{os.path.getsize(args.out) / 1e6:.2f} MB")

    checker = os.path.join(args.test_dir, "make_submission.py")
    if os.path.exists(checker):
        print("\n官方格式檢查：")
        subprocess.run([sys.executable, checker, "--check", os.path.abspath(args.out)],
                       cwd=args.test_dir, check=False)
    else:
        print(f"\n⚠️ 找不到 {checker}，跳過官方格式檢查。送出前務必自己跑一次。")


if __name__ == "__main__":
    main()
