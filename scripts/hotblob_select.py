"""用模組內的局部亮斑分數（`src/pvvlm/hotblob.py`）決定假色 IR 影像上的熱點（RESULTS.md §15.47）。

    .venv-repro/bin/python scripts/hotblob_select.py --base submissions/s036.json --mode intersect --out submissions/_pending.json

只改**假色 IR 影像**（`data/test_set_norm/normalize_manifest.json` 列出的）上的熱點，其他不動：
  intersect  熱點 = base 的熱點 ∩ 亮斑分數 ≥ 門檻   （偏精確率）
  blob       熱點 = 亮斑分數 ≥ 門檻                 （亮斑單獨）
  union      熱點 = base 的熱點 ∪ 亮斑分數 ≥ 門檻   （偏召回率）
不再是熱點的模組改回 solar_panel；新判成熱點的 solar_panel 改成 hotspot；最後依跨模態規則指定成因句。
門檻 0.597 = 訓練集上「亮斑 ÷ 影像前景 p95−p5」的最佳 F1 門檻（全體；遠景 G02 抓到 186／190），**沒有用 LB**。
"""
# ⚠️ 必須早於 numpy / torch / cv2（RESULTS.md §14.26）
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse
import json
import os

import cv2
import numpy as np

THRESHOLD = 0.597


def score_image(gray, polys):
    from pvvlm.hotblob import image_scores

    fg = gray[gray > 12]
    spread = max(np.percentile(fg, 95) - np.percentile(fg, 5), 1) if fg.size > 100 else 1
    b, _ = image_scores(gray, polys)
    return b / spread


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--mode", choices=["intersect", "blob", "union"], required=True)
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    ap.add_argument("--norm-dir", default=os.path.join("data", "test_set_norm"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pvvlm.repro.pin_runtime()
    from pvvlm.postprocess import PANEL_SPLIT, SENT

    sub = json.load(open(a.base))
    palette = set(json.load(open(os.path.join(a.norm_dir, "normalize_manifest.json")))["converted"])
    n = {"hot": 0, "added": 0, "removed": 0}
    for k, objs in sub.items():
        b = os.path.basename(k)
        if "/IR/" not in k or b not in palette:
            continue
        mods = [o for o in objs if o["label"] in ("solar_panel", "hotspot")]
        gray = cv2.imread(os.path.join(a.norm_dir, "IR", "image", b), cv2.IMREAD_GRAYSCALE)
        sc = score_image(gray, [o["points"] for o in mods])
        for o, s in zip(mods, sc):
            was, bright = o["label"] == "hotspot", s >= a.threshold
            now = {"intersect": was and bright, "blob": bright, "union": was or bright}[a.mode]
            if now and not was:
                o["label"] = "hotspot"; n["added"] += 1
            elif was and not now:
                o["label"] = "solar_panel"; o.pop("reason", None); n["removed"] += 1
            n["hot"] += now
    for k, objs in sub.items():  # 依跨模態規則指定熱點的成因句（與 postprocess.build 相同）
        if "/IR/" not in k:
            continue
        eo = sub.get(k.replace("/IR/", "/EO/"), [])
        panels = sum(o["label"] in ("solar_panel", "hotspot") for o in objs)
        for o in objs:
            if o["label"] == "hotspot":
                g = "H1" if any(x["label"] == "crack" for x in eo) else ("H2" if panels >= PANEL_SPLIT else "H3")
                o["reason"] = SENT[g]
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False, allow_nan=False)
    print(f"{a.mode}：假色影像熱點 {n['hot']}（新增 {n['added']}、移除 {n['removed']}）→ {a.out}")


if __name__ == "__main__":
    main()
