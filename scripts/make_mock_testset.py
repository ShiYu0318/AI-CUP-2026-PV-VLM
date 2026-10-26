"""用訓練集的一個切片做出一個**形狀完全像官方測試集**的目錄。

    .venv-repro/bin/python scripts/make_mock_testset.py --n 60 --out mock_test

為什麼一定要做這個
------------------
`scripts/predict.py` 到 2026-09-30 之前**沒有任何資料可以跑**，
而它要負責的事情全部是「錯了就整份提交作廢」的那一類：
key 的字串要與 `test_images.csv` 完全一致、`reason` 不能留空、
EO/IR 的配對要對上、座標不能有 NaN、檔案不能超過 50 MB。

官方的 `make_submission.py --check` 可以驗格式，但前提是**有東西可以驗**。
這支就是把那個前提補上——用訓練集切一份出來，改成測試集的檔名與目錄結構。

⚠️ 這份模擬測試集**只能用來驗管線會不會跑、格式對不對**，
   不能用它的分數當任何依據——那些影像的 GT 就在訓練集裡。
"""
from __future__ import annotations

# ⚠️ **必須早於 numpy / torch / cv2 的 import**：固定執行緒數，
#    否則同一份輸入在不同機器負載下會給出不同的數字（RESULTS.md §14.26）。
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse
import csv
import os
import shutil

from pvvlm.dataset import list_indices


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/train_set")
    ap.add_argument("--out", default="mock_test")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--from-end", action="store_true",
                    help="從尾端取（預設從頭取；尾端比較不會跟常用的冒煙子集重疊）")
    args = ap.parse_args()

    idx = list_indices(args.root)
    picked = idx[-args.n :] if args.from_end else idx[: args.n]

    keys = []
    for m in ("EO", "IR"):
        os.makedirs(os.path.join(args.out, "test", m, "image"), exist_ok=True)
    for k, i in enumerate(picked, 1):
        stem = f"test_{k:03d}"
        for m in ("EO", "IR"):
            src = os.path.join(args.root, "train", m, "image", f"{i}.jpg")
            dst = os.path.join(args.out, "test", m, "image", f"{stem}.jpg")
            shutil.copyfile(src, dst)
            keys.append(f"test/{m}/image/{stem}.jpg")

    with open(os.path.join(args.out, "test_images.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename"])
        for key in keys:
            w.writerow([key])

    # 官方的檢查工具就放在資料集根目錄，照搬過去讓 predict.py 找得到
    checker = os.path.join(args.root, "make_submission.py")
    if os.path.exists(checker):
        shutil.copyfile(checker, os.path.join(args.out, "make_submission.py"))

    print(f"已產生 {args.out}/：{len(picked)} 個 index、{len(keys)} 個 key")
    print(f"  {args.out}/test_images.csv")
    print(f"  {args.out}/test/{{EO,IR}}/image/test_XXX.jpg")
    print("\n接著跑：")
    print(f"  .venv-repro/bin/python scripts/predict.py --test-dir {args.out} --out mock_submission.json")


if __name__ == "__main__":
    main()
