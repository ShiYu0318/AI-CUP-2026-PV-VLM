"""端到端產生提交檔：從官方測試影像一路跑到通過格式檢查的 JSON（docs/07 §五「單一可重現的管線」）。

    .venv-repro/bin/python scripts/run_pipeline.py --weights cache/weights/<三類 YOLO>.pt --note "說明"

步驟
----
1. 測試集 IR 正規化：假色 → 灰階（`scripts/normalize_ir.py`；已存在就略過）
2. YOLO 第一輪：768 輸入（`.venv-yolo`，`scripts/yolo_predict.py`）
3. YOLO 第二輪：依第一輪量到的模組大小逐張放大推論（`--adaptive`）
4. 後處理：`src/pvvlm/postprocess.py`——與離線交叉驗證（`scripts/official_cv.py`）**同一份規則**
5. 寫出提交檔、用官方 kit 的 `make_submission.py --check` 檢查、登記編號（`scripts/submissions.py`）

⚠️ YOLO 推論時 GPU 上不能同時有訓練（RESULTS.md §15.21：MPS 會靜默地回傳 0 個框；`yolo_predict.py` 會擋）。
"""
# ⚠️ 必須早於 numpy / torch / cv2（RESULTS.md §14.26）
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys

import cv2

KIT = os.environ.get("PVVLM_KIT_DIR", os.path.join("data", "author-kit_1012"))
YOLO_PY = os.path.join(".venv-yolo", "bin", "python")


def sh(cmd):
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--test-dir", default=os.path.join("data", "test_set"))
    ap.add_argument("--norm-dir", default=os.path.join("data", "test_set_norm"))
    ap.add_argument("--panel-conf", type=float, default=None)
    ap.add_argument("--anom-conf", type=float, default=None)
    ap.add_argument("--max-crack-scale", type=float, default=None)
    ap.add_argument("--device", default="mps", help="YOLO 推論裝置；GPU 正在訓練時用 cpu")
    ap.add_argument("--imgsz", type=int, default=768,
                    help="第一輪推論尺寸＝模型的訓練尺寸；自動放大的目標模組大小依 imgsz ÷ 768 等比例換算")
    ap.add_argument("--note", default="")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    pvvlm.repro.pin_runtime()
    from pvvlm.postprocess import DEFAULTS, build

    params = {k: (getattr(a, k) if getattr(a, k) is not None else v) for k, v in DEFAULTS.items()}
    wtag = hashlib.sha256(open(a.weights, "rb").read()).hexdigest()[:12]
    work = os.path.join("cache", "pipeline", wtag if a.imgsz == 768 else f"{wtag}_{a.imgsz}")
    os.makedirs(work, exist_ok=True)

    # 1. IR 正規化
    if not os.path.exists(os.path.join(a.norm_dir, "normalize_manifest.json")):
        sh([sys.executable, "scripts/normalize_ir.py", "--src", a.test_dir, "--dst", a.norm_dir])
    # 2、3. YOLO 兩輪（預測依權重快取）
    images = os.path.join(a.norm_dir, "*", "image", "*.jpg")
    p768, pad = os.path.join(work, "pred768.json"), os.path.join(work, "pred_ad.json")
    if not os.path.exists(p768):
        sh([YOLO_PY, "scripts/yolo_predict.py", "--weights", a.weights, "--images", images, "--out", p768,
            "--device", a.device, "--imgsz", str(a.imgsz)])
    if not os.path.exists(pad):
        k = a.imgsz / 768
        sh([YOLO_PY, "scripts/yolo_predict.py", "--weights", a.weights, "--images", images,
            "--adaptive", p768, "--out", pad, "--device", a.device, "--imgsz", str(a.imgsz),
            "--target-eo", f"{127.0 * k:.1f}", "--target-ir", f"{184.0 * k:.1f}"])
    # 4. 後處理（與離線交叉驗證同一份規則）
    first, pred = json.load(open(p768)), json.load(open(pad))
    with open(os.path.join(KIT, "test_images.csv"), encoding="utf-8") as f:
        keys = [r["filename"] for r in csv.DictReader(f)]
    path_of = {k: os.path.abspath(os.path.join(a.norm_dir, k.split("test/", 1)[1])) for k in keys}
    missing = [k for k in keys if path_of[k] not in pred]
    if missing:
        sys.exit(f"YOLO 預測缺 {len(missing)} 張影像（例如 {missing[0]}）")
    widths = {k: cv2.imread(path_of[k], cv2.IMREAD_UNCHANGED).shape[1] for k in keys}
    sub = build({k: pred[path_of[k]] for k in keys}, {k: first[path_of[k]] for k in keys}, widths,
                pair_of=lambda k: k.replace("/EO/", "/IR/") if "/EO/" in k else k.replace("/IR/", "/EO/"),
                modality_of=lambda k: "EO" if "/EO/" in k else "IR", **params)
    # 5. 寫檔、官方檢查、登記
    out = a.out or os.path.join("submissions", f"_pending_pipeline_{os.getpid()}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False, allow_nan=False)
    n = {c: sum(o["label"] == c for v in sub.values() for o in v) for c in ("solar_panel", "crack", "hotspot")}
    print(f"已寫出 {out}：{n}；參數 {params}；權重 {a.weights}（sha256 {wtag}）")
    r = subprocess.run([sys.executable, os.path.join(KIT, "make_submission.py"), "--check", os.path.abspath(out),
                        "--test-images", os.path.abspath(os.path.join(KIT, "test_images.csv"))])
    if r.returncode != 0:
        sys.exit("官方格式檢查沒有通過")
    if a.out is None:
        note = (f"run_pipeline：權重 {a.weights}（{wtag}）、參數 {params}。" + a.note)
        sh([sys.executable, "scripts/submissions.py", "add", out, "--variant", "pipeline", "--note", note])


if __name__ == "__main__":
    main()
