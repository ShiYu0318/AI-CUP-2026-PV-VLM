"""以一份提交為底，把某一類異常整批換成另一份提交的同類物件（RESULTS.md §15.25）。

    .venv-repro/bin/python scripts/graft.py --base submissions/s008.json \\
        --donor submissions/s006.json --label crack --out submissions/_pending_graft.json

做法（每張影像）：
  1. 底稿裡被判成 `label` 的物件 → 改回 solar_panel（拿掉 reason）
  2. 底稿裡與 donor 的 `label` 物件 IoU > 0.5 的物件 → 刪掉（同一片模組，避免重複）
  3. 加入 donor 的 `label` 物件（原樣：座標、reason 都不動）

為什麼：S008（多邊形）的 panel .812、hotspot .251 都比 S006 好，但 crack 為 0（連帶文字分為 0）；
S006（四邊形）的 crack .066、文字 .595。拼起來讓 crack 的配對結果與 S006 逐一相同。
"""
# ⚠️ 必須早於 numpy / torch / cv2（RESULTS.md §14.26）
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse
import json

from pvvlm.geometry import iou


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--donor", required=True)
    ap.add_argument("--label", required=True, choices=["crack", "hotspot", "solar_panel"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base, donor = json.load(open(a.base)), json.load(open(a.donor))
    assert set(base) == set(donor), "兩份提交的影像不同"
    n_rel = n_del = n_add = 0
    if a.label == "solar_panel":
        # 換 panel（§15.49）：保留底稿的異常框，panel 改用 donor 的，並去掉與異常框重疊（IoU > .5）的 donor panel
        for k in base:
            anom = [o for o in base[k] if o["label"] != "solar_panel"]
            give = [o for o in donor[k] if o["label"] == "solar_panel"
                    and not any(iou(o["points"], x["points"]) > 0.5 for x in anom)]
            n_del += sum(o["label"] == "solar_panel" for o in base[k])
            n_add += len(give)
            base[k] = give + anom
        with open(a.out, "w") as f:
            json.dump(base, f, ensure_ascii=False)
        print(f"solar_panel：底稿移除 {n_del}、加入 donor {n_add} → {a.out}")
        return
    for k in base:
        give = [o for o in donor[k] if o["label"] == a.label]
        out = []
        for o in base[k]:
            if give and max(iou(o["points"], g["points"]) for g in give) > 0.5:
                n_del += 1
                continue
            if o["label"] == a.label:
                o = {"label": "solar_panel", "points": o["points"]}
                n_rel += 1
            out.append(o)
        base[k] = out + give
        n_add += len(give)
    with open(a.out, "w") as f:
        json.dump(base, f, ensure_ascii=False)
    print(f"{a.label}：底稿改回 solar_panel {n_rel}、刪除重疊 {n_del}、加入 donor {n_add} → {a.out}")


if __name__ == "__main__":
    main()
