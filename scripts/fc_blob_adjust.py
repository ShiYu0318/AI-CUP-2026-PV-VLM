"""假色 IR 熱點的局部亮斑修正（§15.122）。

在反查亮度圖（data/test_set_lum）上，每片模組校正、減同圖中位樣板後，取內縮 5px 的峰值，
減掉峰值周圍環帶（半徑 4～8px）的中位數，除以同圖模組亮度的穩健尺度 → 突出度。
  --drop-low N：已選熱點中突出度最低的 N 片退回 solar_panel
  --add-thr t：未選模組突出度 ≥ t 的改判 hotspot（成因沿用同圖最常見的熱點成因，沒有就用全體最常見）
只動假色 IR（normalize_manifest 的 converted）。

用法：python scripts/fc_blob_adjust.py --base submissions/s125.json --out submissions/s131.json --drop-low 150
"""
import argparse
import json
import os
import sys
from collections import Counter

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pvvlm.modules import rectify_module  # noqa: E402

YY, XX = np.mgrid[-9:10, -9:10]
RING = (np.hypot(YY, XX) >= 4) & (np.hypot(YY, XX) <= 8)


def blob_scores(lum, polys, margin=5):
    S = np.stack([rectify_module(lum.astype(np.float32), p) for p in polys])
    Z = S - np.median(S.reshape(len(S), -1), 1)[:, None, None]
    T = np.median(Z, 0) if len(S) >= 4 else np.zeros_like(Z[0])
    scale = 1.4826 * np.median(np.abs(Z)) + 1.0
    out = []
    for z in Z:
        r = cv2.GaussianBlur(z - T, (0, 0), 1.0)
        inner = r[margin:-margin, margin:-margin]
        y, x = np.unravel_index(inner.argmax(), inner.shape)
        y, x = y + margin, x + margin
        win = np.pad(r, 9, mode="edge")[y:y + 19, x:x + 19]
        out.append(float((r[y, x] - np.median(win[RING])) / scale))
    return np.asarray(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--drop-low", type=int, default=0)
    ap.add_argument("--add-thr", type=float, default=None)
    ap.add_argument("--lum-dir", default="data/test_set_lum")
    a = ap.parse_args()

    sub = json.load(open(a.base, encoding="utf-8"))
    conv = set(json.load(open(os.path.join(a.lum_dir, "normalize_manifest.json")))["converted"])
    rows = []
    for k, objs in sub.items():
        if "/IR/" not in k or os.path.basename(k) not in conv or not objs:
            continue
        lum = cv2.imread(os.path.join(a.lum_dir, k.split("test/", 1)[1]), cv2.IMREAD_GRAYSCALE)
        for j, b in enumerate(blob_scores(lum, [o["points"] for o in objs])):
            rows.append((b, k, j))
    glob_reason = Counter(o["reason"] for k, objs in sub.items() if os.path.basename(k) in conv
                          for o in objs if o["label"] == "hotspot" and o.get("reason")).most_common(1)[0][0]

    sel = sorted((r for r in rows if sub[r[1]][r[2]]["label"] == "hotspot"), key=lambda r: r[0])
    dropped = sel[:a.drop_low]
    added = [r for r in rows if sub[r[1]][r[2]]["label"] == "solar_panel"
             and a.add_thr is not None and r[0] >= a.add_thr]
    for _, k, j in dropped:
        sub[k][j] = {"label": "solar_panel", "points": sub[k][j]["points"]}
    for _, k, j in added:
        rs = Counter(o["reason"] for o in sub[k] if o["label"] == "hotspot" and o.get("reason")).most_common(1)
        sub[k][j] = {"label": "hotspot", "points": sub[k][j]["points"], "reason": rs[0][0] if rs else glob_reason}
    json.dump(sub, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"假色模組 {len(rows)}；退回 {len(dropped)}（突出度 ≤ {dropped[-1][0]:.2f}）" if dropped else f"假色模組 {len(rows)}；退回 0",
          f"；加判 {len(added)}")


if __name__ == "__main__":
    main()
