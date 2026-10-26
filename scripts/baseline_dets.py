"""把官方 baseline 偵測器（PRB-FPN，YOLOv7 格式 txt）的輸出轉成提交物件（RESULTS.md §15.50）。

    .venv-repro/bin/python scripts/baseline_dets.py --labels cache/bl/det/IR_lut/labels --modality IR --out cache/bl/IR_lut.json

來源：AI CUP 2026 官方 Baseline（競賽頁下載，解壓到 `baseline/`，不在 repo 裡）；偵測器是其中的
PRB-FPN／YOLOv7（GPL-3.0，`baseline/prb/LICENSE.md`）。本腳本不包含它的程式碼，只讀 `detect.py --save-txt` 的輸出檔。
重現步驟見 `repro/README.md`「官方 Baseline」。

txt 每行：類別 中心x 中心y 寬 高 信心（都是 0～1 的比例）；類別順序取自官方權重：0 crack、1 hotspot、2 solar_panel。
輸出 {"test/<M>/image/<檔名>": [{"label", "points"（四角）, "c"}...]}，key 與官方 test_images.csv 相同。
"""
import argparse
import json
import os

NAMES = {0: "crack", 1: "hotspot", 2: "solar_panel"}
SIZE = {"EO": (1920, 1080), "IR": (640, 512)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--modality", choices=["EO", "IR"], required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    W, H = SIZE[a.modality]
    out = {}
    for f in sorted(os.listdir(a.labels)):
        objs = []
        for line in open(os.path.join(a.labels, f)):
            k, xc, yc, w, h, c = line.split()
            xc, yc, w, h = float(xc) * W, float(yc) * H, float(w) * W, float(h) * H
            x0, y0, x1, y1 = max(0, xc - w / 2), max(0, yc - h / 2), min(W, xc + w / 2), min(H, yc + h / 2)
            if x1 - x0 < 1 or y1 - y0 < 1:
                continue
            objs.append({"label": NAMES[int(k)], "points": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], "c": float(c)})
        out[f"test/{a.modality}/image/{f[:-4]}.jpg"] = objs
    json.dump(out, open(a.out, "w"))
    print(f"{len(out)} 張 → {a.out}")


if __name__ == "__main__":
    main()
