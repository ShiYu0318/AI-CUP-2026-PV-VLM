"""把訓練標註轉成 YOLO 實例分割格式（類別無關：一類「模組」）。

    .venv-repro/bin/python scripts/yolo_data.py [--fold 0] [--all]

- 異常框就是整片模組（RESULTS.md §15.15），所以三類全部當成同一類；分類交給 DINOv2
- 驗證集 = v4 場景分組的第 `fold` 折（`--all` 則全部進訓練、只留 val 給 ultralytics 看曲線）
- 影像用符號連結，不複製
輸出 cache/yolo/<name>/{images,labels}/{train,val}/ 與 data.yaml
"""
from __future__ import annotations

# ⚠️ 必須早於 numpy / torch / cv2（RESULTS.md §14.26）
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse
import os
import shutil

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--all", action="store_true", help="全部影像都進訓練（產生測試提交用）")
    ap.add_argument("--official-fold", type=int, default=None,
                    help="改用官方 train_groups.csv 的第 K 折（scene.OFFICIAL_FOLDS，§15.42）")
    ap.add_argument("--classes", type=int, choices=[1, 3], default=1,
                    help="1 = 類別無關的模組；3 = solar_panel / crack / hotspot 直接偵測（§15.26）")
    a = ap.parse_args()

    from pvvlm.dataset import image_path, list_indices, load_split
    from pvvlm.scene import cv_splits

    root = "data/train_set"
    idx = list_indices(root)
    if a.official_fold is not None:
        from pvvlm.scene import official_cv_splits

        tr, va = official_cv_splits(idx)[a.official_fold]
    else:
        tr, va = cv_splits(root, idx, k=4)[a.fold]
    if a.all:
        tr = sorted(idx)
    base = f"of{a.official_fold}" if a.official_fold is not None else f"fold{a.fold}"
    name = ("all" if a.all else base) + ("_3cls" if a.classes == 3 else "")
    cls_of = {"solar_panel": 0, "crack": 1, "hotspot": 2}
    out = os.path.abspath(f"cache/yolo/{name}")
    shutil.rmtree(out, ignore_errors=True)
    n = {"train": 0, "val": 0}
    for split, ids in (("train", tr), ("val", va)):
        os.makedirs(f"{out}/images/{split}"); os.makedirs(f"{out}/labels/{split}")
        for m in ("EO", "IR"):
            S = load_split(root, ids, modality=m)
            for i in ids:
                src = os.path.abspath(str(image_path(root, i, m)))
                h, w = cv2.imread(src, cv2.IMREAD_UNCHANGED).shape[:2]
                stem = f"{m}_{i}"
                os.symlink(src, f"{out}/images/{split}/{stem}.jpg")
                with open(f"{out}/labels/{split}/{stem}.txt", "w") as f:
                    for s in S[(i, m)].shapes:
                        xy = " ".join(f"{min(max(x / w, 0), 1):.6f} {min(max(y / h, 0), 1):.6f}" for x, y in s.points)
                        f.write(f"{cls_of[s.label] if a.classes == 3 else 0} {xy}\n")
                n[split] += 1
    with open(f"{out}/data.yaml", "w") as f:
        names = "  0: solar_panel\n  1: crack\n  2: hotspot\n" if a.classes == 3 else "  0: module\n"
        f.write(f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n{names}")
    print(f"{name}: train {n['train']} 張、val {n['val']} 張 → {out}/data.yaml")


if __name__ == "__main__":
    main()
