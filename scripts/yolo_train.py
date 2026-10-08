"""在 Apple Silicon（MPS）上訓練類別無關的模組實例分割（YOLO26-seg）。

    .venv-yolo/bin/python scripts/yolo_train.py --data cache/yolo/fold0/data.yaml --name fold0_s

⚠️ 用獨立的 `.venv-yolo`：ultralytics 會帶進 opencv 5.x，不能污染 `.venv-repro`
   （§15.7 的逐位元等價只對 `.venv-repro` 成立）。
"""
import argparse
import os

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="cache/weights/yolo26s-seg.pt")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=2)
    a = ap.parse_args()
    YOLO(a.model).train(
        data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device="mps",
        workers=4, seed=0, deterministic=True, patience=15,
        project=os.path.abspath("cache/yolo_runs"), name=a.name, exist_ok=True,
        degrees=10.0, perspective=0.0005, flipud=0.5, fliplr=0.5,
        plots=False, verbose=True,
    )


if __name__ == "__main__":
    main()
