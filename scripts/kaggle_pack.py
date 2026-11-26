"""打包上傳 Kaggle 的資料集（kaggle/pv_train.ipynb 用，docs/12）。

    .venv-repro/bin/python scripts/kaggle_pack.py            # → cache/kaggle/pv-vlm-data/（資料夾）與 .zip
    .venv-repro/bin/python scripts/kaggle_pack.py --no-zip   # 只產生資料夾（例如用 kaggle CLI 上傳）

內容（pvdata/）：
- images/、labels/：訓練影像池（EO_train_xxxx.jpg、IR_train_xxxx.jpg，2092 張）與 YOLO-seg 三類標註
  （solar_panel / crack / hotspot；與 cache/yolo/all_3cls、of*_3cls 逐檔相同）
- splits/{all,of0..of3}_{train,val}.txt：檔名清單（all 的 val 是 train 的子集，只用來看曲線；of* 是官方 12 組 4 折）
- test/{EO,IR}/image/：管線用的測試影像（data/test_set_lum，假色 IR 已用 BT.601 轉灰階）＋ normalize_manifest.json
- ocv/of{k}/{palette,zoom}/：官方折驗證集的假色模擬與遠景版本（orig 就是影像池本身）
- tools/yolo_predict.py：與本機管線同一支推論程式（輸出格式、四邊形轉換、依模組大小放大都相同）
- meta.json：檔案數與版本

測試影像只用來推論，不進任何訓練（N15）。
"""
import argparse
import glob
import json
import os
import shutil

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def link_or_copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(os.path.realpath(src), dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "cache", "kaggle", "pv-vlm-data"))
    ap.add_argument("--no-zip", action="store_true")
    a = ap.parse_args()
    root = os.path.join(a.out, "pvdata")
    if os.path.exists(a.out):
        shutil.rmtree(a.out)
    yolo = os.path.join(REPO, "cache", "yolo")
    meta = {"splits": {}}
    # 1. 影像池與標註（all_3cls 的 train 含全部 2092 張）
    for img in sorted(glob.glob(os.path.join(yolo, "all_3cls", "images", "train", "*.jpg"))):
        name = os.path.basename(img)
        link_or_copy(img, os.path.join(root, "images", name))
        link_or_copy(os.path.join(yolo, "all_3cls", "labels", "train", name[:-4] + ".txt"),
                     os.path.join(root, "labels", name[:-4] + ".txt"))
    pool = set(os.listdir(os.path.join(root, "images")))
    meta["images"] = len(pool)
    # 2. 切分清單
    os.makedirs(os.path.join(root, "splits"), exist_ok=True)
    for split, ds in [("all", "all_3cls")] + [(f"of{k}", f"of{k}_3cls") for k in range(4)]:
        for part in ("train", "val"):
            names = sorted(os.listdir(os.path.join(yolo, ds, "images", part)))
            assert set(names) <= pool, (split, part)
            with open(os.path.join(root, "splits", f"{split}_{part}.txt"), "w") as f:
                f.write("\n".join(names) + "\n")
            meta["splits"][f"{split}_{part}"] = len(names)
    # 3. 測試影像（管線用的 BT.601 版本）
    src = os.path.join(REPO, "data", "test_set_lum")
    for img in sorted(glob.glob(os.path.join(src, "*", "image", "*.jpg"))):
        link_or_copy(img, os.path.join(root, "test", os.path.relpath(img, src)))
    shutil.copyfile(os.path.join(src, "normalize_manifest.json"), os.path.join(root, "test", "normalize_manifest.json"))
    meta["test"] = len(glob.glob(os.path.join(root, "test", "*", "image", "*.jpg")))
    # 4. 官方折驗證集的假色模擬與遠景版本
    for k in range(4):
        for v in ("palette", "zoom"):
            for img in sorted(glob.glob(os.path.join(REPO, "cache", "ocv", f"of{k}", v, "*.jpg"))):
                link_or_copy(img, os.path.join(root, "ocv", f"of{k}", v, os.path.basename(img)))
            meta["splits"][f"ocv_of{k}_{v}"] = len(os.listdir(os.path.join(root, "ocv", f"of{k}", v)))
    # 5. 推論程式
    link_or_copy(os.path.join(REPO, "scripts", "yolo_predict.py"), os.path.join(root, "tools", "yolo_predict.py"))
    with open(os.path.join(root, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1))
    if not a.no_zip:
        z = shutil.make_archive(a.out, "zip", a.out)
        print(f"→ {z}（{os.path.getsize(z) / 2**30:.2f} GB）")


if __name__ == "__main__":
    main()
