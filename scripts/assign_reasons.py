"""依跨模態情境逐一指定成因句（RESULTS.md §15.40）。框與類別完全不動，只改 reason。

    .venv-repro/bin/python scripts/assign_reasons.py --base submissions/s032.json --out submissions/_pending.json \\
        [--crack-mode rule|C1|C2] [--hot-mode rule|H2]

為什麼：官方文字分（evaluation kit README 第 7 節）對每個配對成功的 GT，取 reason 與「該 GT 所屬成因類別
每一句參考描述」的 BERTScore 最高值，再對成因類別取**調和平均**——任一類別平均偏低，總分就被拉低。
訓練集的成因由「同編號另一張影像有沒有異常」與面板數決定（官方課程影片 [43:41]、[46:01]；
`scripts/reason_groups.py` 的統計）：

  裂痕：同編號 IR 有熱點 → C1（導電受損）；沒有 → C2（表面破損／外力）
  熱點：同編號 EO 有裂痕 → H1（模組板破裂）；沒有 → 面板 ≥ 40 片 H2（隱裂／電性），否則 H3（旁路二極體）

每群用訓練集出現最多次的句子（假設參考描述就是訓練集的 reason，與其中一句相同時 s ≈ 1）。
「同編號另一張影像有沒有異常」用的是**我們自己的預測**（不是 GT）。
"""
import argparse
import json
import os

SENT = {
    "C1": "該片模組的板體破裂，損傷不僅止於表面。",
    "C2": "模組表層局部碎裂，損傷範圍有限。",
    "H1": "初步研判模組板破裂造成電流傳導異常，局部電阻升高而過熱。",
    "H2": "研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。",
    "H3": "推測旁路二極體處於導通狀態，造成該電池串電流繞流而發熱。",
}
PANEL_SPLIT = 40  # 訓練集：H2 的影像面板數中位 64～96、H3 為 16～33


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--crack-mode", choices=["rule", "C1", "C2"], default="rule")
    ap.add_argument("--hot-mode", choices=["rule", "H2"], default="rule")
    a = ap.parse_args()
    sub = json.load(open(a.base))
    has = {k: {o["label"] for o in v} for k, v in sub.items()}
    n = {}
    for k, objs in sub.items():
        b = os.path.basename(k)
        if "/EO/" in k:
            ir_hot = "hotspot" in has.get(f"test/IR/image/{b}", set())
            for o in objs:
                if o["label"] == "crack":
                    g = ("C1" if ir_hot else "C2") if a.crack_mode == "rule" else a.crack_mode
                    o["reason"] = SENT[g]; n[g] = n.get(g, 0) + 1
        else:
            eo_crack = "crack" in has.get(f"test/EO/image/{b}", set())
            panels = sum(o["label"] in ("solar_panel", "hotspot") for o in objs)
            for o in objs:
                if o["label"] == "hotspot":
                    if a.hot_mode == "H2":
                        g = "H2"
                    else:
                        g = "H1" if eo_crack else ("H2" if panels >= PANEL_SPLIT else "H3")
                    o["reason"] = SENT[g]; n[g] = n.get(g, 0) + 1
    with open(a.out, "w") as f:
        json.dump(sub, f, ensure_ascii=False)
    print(f"成因分配 {dict(sorted(n.items()))} → {a.out}")


if __name__ == "__main__":
    main()
