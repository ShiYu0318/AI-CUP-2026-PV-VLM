"""兩階段管線的第二階段：YOLO26-cls 判斷每片模組「正常／異常」（RESULTS.md §15.61）。

    .venv-yolo/bin/python scripts/module_cls.py train --data cache/modcls/IR_of1 --name IR_of1_s
    .venv-yolo/bin/python scripts/module_cls.py eval  --data cache/modcls/IR_f0 --weights cache/yolo_runs/cls/IR_f0_s/weights/best.pt

- 資料由 `scripts/module_crops.py` 產生（Ultralytics 分類格式）
- eval：`.venv-yolo` 推論出異常機率（`val_probs_*.npz`）→ 自動交給 `.venv-repro` 用 sklearn 算模組層級 AUC／AP／最佳 F1，
  原圖與假色模擬分開（`val_meta.json`）。`.venv-yolo` 刻意不裝 sklearn／scipy（版本鎖定、與主管線隔離）
⚠️ 訓練期間不要並行其他吃記憶體的工作（24 GB 機器；記憶 no-concurrent-jobs-during-training）
"""
import argparse
import json
import os
import sys

import numpy as np


def train(a):
    from ultralytics import YOLO

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from yolo_train import _plot_curves  # 每個 epoch 更新 curves.png（分類的 results.csv 欄位不同，畫不出就略過）

    model = YOLO(weights_path(a.model))
    model.add_callback("on_fit_epoch_end", _plot_curves)
    model.train(data=os.path.abspath(a.data), imgsz=224, epochs=a.epochs, batch=a.batch, device=a.device,
                workers=4, seed=0, deterministic=True, project=os.path.abspath("cache/yolo_runs/cls"), name=a.name,
                exist_ok=True, fliplr=0.5, flipud=0.5, degrees=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.2,
                erasing=0.0, auto_augment=None, patience=10, plots=False)


def weights_path(name):
    """預訓練權重一律放 `cache/weights/`。⚠️ 只給檔名時 Ultralytics 會下載到**目前資料夾**（專案根目錄）。"""
    if os.path.exists(name) or os.path.dirname(name):
        return name
    from ultralytics.utils.downloads import attempt_download_asset

    path = os.path.join("cache", "weights", name)
    if not os.path.exists(path):
        attempt_download_asset(path)
    return path


def probs(weights, files, device, batch=64):
    from ultralytics import YOLO

    model = YOLO(weights)
    names = model.names
    anom = next(i for i, n in names.items() if n != "normal")
    out = []
    for s in range(0, len(files), batch):
        for r in model.predict(files[s:s + batch], imgsz=224, device=device, verbose=False):
            out.append(float(r.probs.data[anom]))
    return np.array(out)


def predict_val(a):
    """（`.venv-yolo`）驗證小圖 → 異常機率，連同標籤存成 `<data>/val_probs_<run>.npz`；指標交給 `.venv-repro` 算。"""
    meta = json.load(open(os.path.join(a.data, "val_meta.json")))
    anom = next(d for d in os.listdir(os.path.join(a.data, "val")) if d != "normal")
    files = [os.path.join(a.data, "val", anom if m["y"] else "normal", m["f"]) for m in meta]
    p = probs(a.weights, files, a.device)
    run = os.path.basename(os.path.dirname(os.path.dirname(a.weights)))
    out = os.path.join(a.data, f"val_probs_{run}.npz")
    np.savez(out, p=p, y=np.array([m["y"] for m in meta]), palette=np.array([m["palette"] for m in meta]))
    print(f"已寫出 {out}")
    return out


def score(path):
    """（`.venv-repro`，有 sklearn）模組層級 AUC／AP／最佳 F1，原圖與假色模擬分開。

    為什麼不在 `.venv-yolo` 算：那個環境刻意不裝 sklearn／scipy（版本鎖定、與主管線隔離）；
    自己用 numpy 寫的 AP 在機率大量同分（分類器常飽和在 0／1）時與 sklearn 不一致（.5798 對 .5339）。
    """
    from sklearn.metrics import average_precision_score, roc_auc_score

    d = np.load(path)
    p, y, pal = d["p"], d["y"], d["palette"]
    for name, sel in (("原圖", ~pal), ("假色模擬", pal)):
        if sel.sum() == 0 or y[sel].sum() == 0:
            continue
        yy, pp = y[sel], p[sel]
        f1 = max((2 * ((pp >= t) & (yy == 1)).sum() / ((pp >= t).sum() + yy.sum()), t) for t in np.unique(pp))
        print(f"{name:6s} 模組 {len(yy)}、異常 {yy.sum()}｜AUC {roc_auc_score(yy, pp):.3f}  AP {average_precision_score(yy, pp):.3f}"
              f"  最佳 F1 {f1[0]:.3f}（門檻 {f1[1]:.3f}）")


def evaluate(a):
    """先在 `.venv-yolo` 推論，再交給 `.venv-repro` 算指標。"""
    import subprocess

    out = predict_val(a)
    subprocess.run([os.path.join(".venv-repro", "bin", "python"), os.path.abspath(__file__), "score", out], check=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--model", default="cache/weights/yolo26s-cls.pt", help="只給檔名時下載到 cache/weights/")
    t.add_argument("--name", required=True)
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--device", default="mps")
    e = sp.add_parser("eval")
    e.add_argument("--data", required=True)
    e.add_argument("--weights", required=True)
    e.add_argument("--device", default="mps")
    sc = sp.add_parser("score", help="（.venv-repro）讀 val_probs_*.npz 算指標")
    sc.add_argument("path")
    a = ap.parse_args()
    if a.cmd == "train":
        train(a)
    elif a.cmd == "eval":
        evaluate(a)
    else:
        score(a.path)


if __name__ == "__main__":
    main()
