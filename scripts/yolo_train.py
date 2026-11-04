"""在 Apple Silicon（MPS）上訓練類別無關的模組實例分割（YOLO26-seg）。

    .venv-yolo/bin/python scripts/yolo_train.py --data cache/yolo/fold0/data.yaml --name fold0_s

進度與曲線：另開一個終端機跑 `.venv-yolo/bin/python scripts/train_watch.py --watch 60`；
每個 epoch 結束時也會自動更新 `cache/yolo_runs/<名稱>/curves.png`。

⚠️ 用獨立的 `.venv-yolo`：ultralytics 會帶進 opencv 5.x，不能污染 `.venv-repro`
   （§15.7 的逐位元等價只對 `.venv-repro` 成立）。
"""
import argparse
import os
import sys

import torch
from ultralytics import YOLO

# ⚠️ MPS 的 nonzero 會隨機回傳越界索引（RESULTS.md §15.19：
#    `index 11584 is out of bounds: 0, range 0 to 4`，在 ultralytics/utils/loss.py 的
#    `fg_mask.nonzero()`）。MPS 張量改到 CPU 上算，結果搬回原裝置；其他裝置不受影響。
_nonzero = torch.Tensor.nonzero


def _safe_nonzero(self, *args, **kwargs):
    if self.device.type != "mps":
        return _nonzero(self, *args, **kwargs)
    r = _nonzero(self.cpu(), *args, **kwargs)
    return tuple(t.to(self.device) for t in r) if isinstance(r, tuple) else r.to(self.device)


torch.Tensor.nonzero = _safe_nonzero


def _plot_curves(trainer):
    """每個 epoch 結束時更新 curves.png；畫圖失敗不能讓訓練中斷。"""
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from train_watch import plot

        plot(str(trainer.save_dir))
    except Exception as e:  # noqa: BLE001
        print(f"⚠️ 曲線圖更新失敗（訓練不受影響）：{e!r}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="cache/weights/yolo26s-seg.pt")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--scale", type=float, default=0.5, help="縮放增強幅度（0.9 → 0.1～1.9 倍，模擬遠景小模組，§15.27）")
    ap.add_argument("--save-period", type=int, default=-1, help="每 N 個 epoch 另存一份權重（長訓練時拿中途的權重先評估）")
    ap.add_argument("--no-cos-lr", action="store_true", help="線性學習率（重現 cos_lr 預設之前的模型，例如 syn2）")
    ap.add_argument("--resume", default=None, help="從某次中斷的 last.pt 接著訓練（沿用原本的設定與輸出資料夾）")
    a = ap.parse_args()
    if a.resume:
        model = YOLO(a.resume)
        model.add_callback("on_fit_epoch_end", _plot_curves)
        model.train(resume=True)
        return
    model = YOLO(a.model)
    model.add_callback("on_fit_epoch_end", _plot_curves)
    model.train(
        data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device="mps",
        workers=4, seed=0, deterministic=True, patience=15,
        project=os.path.abspath("cache/yolo_runs"), name=a.name, exist_ok=True,
        degrees=10.0, perspective=0.0005, flipud=0.5, fliplr=0.5, scale=a.scale,
        save_period=a.save_period, cos_lr=not a.no_cos_lr,
        plots=False, verbose=True,
    )


if __name__ == "__main__":
    main()
