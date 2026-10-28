"""兩階段管線的第二階段：YOLO26-cls 判斷每片模組「正常／異常」（RESULTS.md §15.61）。

    .venv-yolo/bin/python scripts/module_cls.py train --data cache/modcls/IR_f0 --model yolo26s-cls.pt --name IR_f0_s
    .venv-yolo/bin/python scripts/module_cls.py eval  --data cache/modcls/IR_f0 --weights cache/yolo_runs/cls/IR_f0_s/weights/best.pt

- 資料由 `scripts/module_crops.py` 產生（Ultralytics 分類格式）
- eval：驗證小圖 → 異常機率 → 模組層級 AUC／AP／最佳 F1，原圖與假色模擬分開算（`val_meta.json`）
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

    model = YOLO(a.model)
    model.add_callback("on_fit_epoch_end", _plot_curves)
    model.train(data=os.path.abspath(a.data), imgsz=224, epochs=a.epochs, batch=a.batch, device=a.device,
                workers=4, seed=0, deterministic=True, project=os.path.abspath("cache/yolo_runs/cls"), name=a.name,
                exist_ok=True, fliplr=0.5, flipud=0.5, degrees=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.2,
                erasing=0.0, auto_augment=None, patience=10, plots=False)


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


def roc_auc_score(y, p):
    """numpy 版（`.venv-yolo` 沒有 sklearn／scipy，套件版本鎖定，不為了算指標加套件）；同分取平均名次。"""
    u, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
    r = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision_score(y, p):
    o = np.argsort(-p, kind="stable")
    y = y[o]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / max(y.sum(), 1))


def evaluate(a):

    meta = json.load(open(os.path.join(a.data, "val_meta.json")))
    anom = next(d for d in os.listdir(os.path.join(a.data, "val")) if d != "normal")
    files = [os.path.join(a.data, "val", anom if m["y"] else "normal", m["f"]) for m in meta]
    p = probs(a.weights, files, a.device)
    y = np.array([m["y"] for m in meta])
    pal = np.array([m["palette"] for m in meta])
    for name, sel in (("原圖", ~pal), ("假色模擬", pal)):
        if sel.sum() == 0 or y[sel].sum() == 0:
            continue
        yy, pp = y[sel], p[sel]
        f1 = max((2 * ((pp >= t) & (yy == 1)).sum() / ((pp >= t).sum() + yy.sum()), t) for t in np.unique(pp))
        print(f"{name:6s} 模組 {len(yy)}、{anom} {yy.sum()}｜AUC {roc_auc_score(yy, pp):.3f}  AP {average_precision_score(yy, pp):.3f}"
              f"  最佳 F1 {f1[0]:.3f}（門檻 {f1[1]:.3f}）")
    np.save(os.path.join(a.data, f"val_probs_{os.path.basename(os.path.dirname(os.path.dirname(a.weights)))}.npy"), p)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--model", default="yolo26s-cls.pt")
    t.add_argument("--name", required=True)
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--device", default="mps")
    e = sp.add_parser("eval")
    e.add_argument("--data", required=True)
    e.add_argument("--weights", required=True)
    e.add_argument("--device", default="mps")
    a = ap.parse_args()
    train(a) if a.cmd == "train" else evaluate(a)


if __name__ == "__main__":
    main()
