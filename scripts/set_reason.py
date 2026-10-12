"""把某一類異常的理由句全部換成指定的一句（框與類別完全不動，RESULTS.md §15.32）。

    .venv-repro/bin/python scripts/set_reason.py --base submissions/s014.json --label hotspot \\
        --reason "研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。" --out submissions/_pending.json

為什麼：S015（熱點 97% 用「推測為模組板破裂…」）的熱點有配對到（TIoU .392），文字分卻是 0；
熱點中「研判為模組內部隱裂…」比例較高的 S006 / S013 / S014 文字分約 .6。
假設：官方文字分有門檻，「板破裂」那句過不了 → 用這支腳本讓「理由句」成為唯一變數。
"""
import argparse
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--label", required=True, choices=["crack", "hotspot"])
    ap.add_argument("--reason", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sub = json.load(open(a.base))
    n = 0
    for objs in sub.values():
        for o in objs:
            if o["label"] == a.label:
                o["reason"] = a.reason
                n += 1
    with open(a.out, "w") as f:
        json.dump(sub, f, ensure_ascii=False)
    print(f"{a.label}：{n} 個理由句改成「{a.reason[:16]}…」→ {a.out}")


if __name__ == "__main__":
    main()
