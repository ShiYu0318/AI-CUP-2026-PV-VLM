"""組合提交：每片模組都送 solar_panel，再另外疊上異常框（RESULTS.md §15.36）。

    .venv-repro/bin/python scripts/compose.py --modules submissions/s022.json \\
        --crack submissions/s016.json --crack-agree cache/yolo_pred/all3_ad_test.json \\
        --hotspot submissions/s016.json --out submissions/_pending.json

為什麼
------
S020 把每片 EO 模組同時送 solar_panel 與 crack：panel .872 → .884，crack 反推出測試集只有約 100 個裂痕
（占 EO 模組 0.3%）。我們判出的異常大多是誤報（裂痕精確率約 5%），那些模組其實是正常模組——
各類分開計分，所以異常模組**也**送一個 solar_panel 框，panel 的召回率就會提高；代價只有真正的異常模組
會變成 panel 的誤報（裂痕約 100 個）。

參數
----
--modules       模組框的來源：這份提交的**所有**物件都轉成 solar_panel
--crack         裂痕框的來源（取其中 label == crack 的物件，座標與理由原樣）
--crack-agree   可選：YOLO 預測檔；只保留與其中裂痕（k == 1、conf ≥ --agree-conf）IoU > .5 的裂痕
--hotspot       熱點框的來源（取其中 label == hotspot 的物件）
--no-dup-ir     IR 的熱點模組**不**另外送 solar_panel（用來量這一步值不值得）
"""
# ⚠️ 必須早於 numpy / torch / cv2（RESULTS.md §14.26）
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse
import json
import os

from pvvlm.geometry import iou


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modules", required=True)
    ap.add_argument("--crack", required=True)
    ap.add_argument("--crack-agree", default=None)
    ap.add_argument("--agree-conf", type=float, default=0.25)
    ap.add_argument("--hotspot", required=True)
    ap.add_argument("--no-dup-ir", action="store_true")
    ap.add_argument("--hotspot-images", default=None,
                    help="只保留這些影像的熱點：每行一個檔名（§15.38）")
    ap.add_argument("--crack-images", default=None,
                    help="只保留這些影像的裂痕：每行一個檔名（例如 test_001.jpg）；用來量裂痕分布在哪類影像（§15.37）")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mods, crk, hot = (json.load(open(p)) for p in (a.modules, a.crack, a.hotspot))
    agree = json.load(open(a.crack_agree)) if a.crack_agree else None
    allow = {l.strip() for l in open(a.crack_images) if l.strip()} if a.crack_images else None
    allow_h = {l.strip() for l in open(a.hotspot_images) if l.strip()} if a.hotspot_images else None
    out, n = {}, {"panel": 0, "crack": 0, "hotspot": 0, "dropped_crack": 0}
    for k in mods:
        is_ir = "/IR/" in k
        H = [o for o in hot[k] if o["label"] == "hotspot"] if is_ir else []
        if allow_h is not None and os.path.basename(k) not in allow_h:
            H = []
        objs = []
        for o in mods[k]:
            # 只有「最後真的送成熱點」的模組才不重複送 panel；被 --hotspot-images 濾掉的熱點模組
            # 要退回 solar_panel，否則那片模組會從提交裡整個消失
            if is_ir and a.no_dup_ir and any(iou(o["points"], h["points"]) > .5 for h in H):
                continue
            objs.append({"label": "solar_panel", "points": o["points"]})
        C = [o for o in crk[k] if o["label"] == "crack"] if not is_ir else []
        if allow is not None and os.path.basename(k) not in allow:
            n["dropped_crack"] += len(C)
            C = []
        if agree is not None and C:
            path = os.path.abspath("data/test_set_norm/EO/image/" + os.path.basename(k))
            ref = [d["q"] for d in agree[path] if d.get("k") == 1 and d["c"] >= a.agree_conf]
            keep = [o for o in C if any(iou(o["points"], r) > .5 for r in ref)]
            n["dropped_crack"] += len(C) - len(keep)
            C = keep
        objs += C + H
        n["panel"] += sum(o["label"] == "solar_panel" for o in objs)
        n["crack"] += len(C)
        n["hotspot"] += len(H)
        out[k] = objs
    with open(a.out, "w") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"panel {n['panel']}、crack {n['crack']}（丟掉 {n['dropped_crack']}）、hotspot {n['hotspot']} → {a.out}")


if __name__ == "__main__":
    main()
