"""從既有提交只保留機率最高的 K 個異常，其餘改回 solar_panel（框完全不動）。

    .venv-repro/bin/python scripts/relabel.py --base submissions/s006.json \\
        --pred cache/yolo_pred/f0ep1_test.json --probs-tag f0ep1_test_{m}_ctx --crack-top 150

為什麼（RESULTS.md §15.24）
---------------------------
S006 判了 683 個裂痕、crack TIoU 只有 0.066——若測試集裂痕不多，精確率才是瓶頸。
這支腳本讓「異常數量」成為唯一變數，用 LB 量出測試集的先驗。
機率來自 `scripts/clslab.py` 的快取，已驗證與 S006 的判斷逐片一致（前 683 名＝S006 的 683 個裂痕）。
"""
# ⚠️ 必須早於 numpy / torch / cv2（RESULTS.md §14.26）
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--pred", required=True, help="產生 base 時用的 YOLO 預測檔")
    ap.add_argument("--probs-tag", required=True, help="cache/clslab_p_<tag>.npy，{m} 會換成 EO / IR")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--crack-top", type=int, default=None)
    ap.add_argument("--hotspot-top", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sub = json.load(open(a.base))
    d = json.load(open(a.pred))
    for m, an, top in (("EO", "crack", a.crack_top), ("IR", "hotspot", a.hotspot_top)):
        if top is None:
            continue
        p = np.load(f"cache/clslab_p_{a.probs_tag.format(m=m)}.npy")
        refs, j = [], 0
        for k in sorted(x for x in d if f"/{m}/" in x):
            key = f"test/{m}/image/{os.path.basename(k)}"
            qs = [v["q"] for v in d[k] if v["c"] >= a.conf]
            objs = sub[key]
            assert len(objs) == len(qs), f"{key}：框數不一致，base 不是由這份預測檔產生的"
            for q, o in zip(qs, objs):
                assert np.abs(np.array(q) - np.array(o["points"])).max() < 0.5, f"{key}：框座標不一致"
                refs.append((o, p[j]))
                j += 1
        cur = [(o, pr) for o, pr in refs if o["label"] == an]
        keep = {id(o) for o, _ in sorted(cur, key=lambda t: -t[1])[:top]}
        for o, _ in cur:
            if id(o) not in keep:
                o["label"] = "solar_panel"
                o.pop("reason", None)
        print(f"{m}：{an} {len(cur)} → {min(top, len(cur))} 個（保留機率最高者）")
    with open(a.out, "w") as f:
        json.dump(sub, f, ensure_ascii=False)
    print(f"→ {a.out}")


if __name__ == "__main__":
    main()
