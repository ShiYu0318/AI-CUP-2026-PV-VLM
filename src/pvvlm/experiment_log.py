"""實驗登錄：每一次量測都進 CSV，含機器時間。

為什麼要記機器時間
------------------
「這個增益值不值得」不能只看增益，要除以成本。而事後從散落的 log 裡撈時間
非常痛苦。AI-CUP-2026-GO 的實測：最貴的實驗（186 分鐘）只換到 +0.0018，
最便宜的（8 分鐘）換到 +0.0264——**成本與增益幾乎不相關**。
這正是要把時間記下來才看得到的事。

    .venv/bin/python -m pvvlm.experiment_log rank     # 增益 vs 機器時間
    .venv/bin/python -m pvvlm.experiment_log tail 20

GATE_VERSION
------------
gate 的基準（`production`）只在**同一個 GATE_VERSION** 底下可比。
換了量測協定、換了評分器、官方 evaluation kit 公布——都要 bump 這個版本，
系統會自動作廢舊基準並要求重量。

⚠️ 這條規則是用機制而不是文件執行的，因為文件擋不住這種錯。
GO 專案真的踩過：管線換了、gate 也換了，但 `production` 還是舊尺的數字，
下一個實驗拿新尺的分數去比舊尺的基準，**假性通過 +0.008**——
而那 0.008 只是換了評分標準。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import time
from datetime import datetime

#: 換量測協定就 bump。見上面的說明。
GATE_VERSION = "2026-10-07.scene-grouped-v4"
#: 版本歷史（換版就等於換尺，舊基準一律作廢）
#:   2026-09-22.tiou-family-v1  整族 TIoU 協定；沒有文字分的變體回報 F1_TIoU
#:   2026-09-23.total-f1-v2     一律回報 0.7·TIoU + 0.3·TEXT，未配對的文字分算 0。
#:                              v1 下「不寫理由」與「有寫理由」的變體是兩把尺，
#:                              相比會憑空多出 +0.2 量級的假性增益。
#:   2026-09-27.pinned-threads-v3  固定執行緒數（`pvvlm.repro`）。
#:                              v2 下同一個變體、同一組 seed、兩個行程的整族平均
#:                              差 **0.00105**（機器負載不同 → 歸約順序不同），
#:                              與 FLOOR 0.0015 同量級——所以 v2 底下所有
#:                              |delta| < ~0.003 的判定都是未定的（§14.26）。
#:                              ⚠️ `repro.THREADS` 改值也要 bump。
#:   2026-10-07.scene-grouped-v4  交叉驗證改成**場景分組＋分層**（門檻 0.90）。
#:                              v3 以前依影像編號切：一半的驗證影像在訓練折裡有
#:                              近乎重複的影格（相似度 >0.95），CV 大半量的是
#:                              「認不認得看過的場景」，而測試集幾乎全是新場景
#:                              （§15.5）。v3 以前的所有絕對分數都被高估。

FIELDS = (
    "date",
    "gate_version",
    "name",
    "stage",
    "score",
    "std",
    "delta",
    "minutes",
    "protocol_scores",
    "passed",
    "note",
)

DEFAULT_PATH = os.path.join("cache", "experiments.csv")


def append(
    path=DEFAULT_PATH,
    *,
    name,
    stage,
    score,
    std=None,
    delta=None,
    minutes=None,
    protocol_scores=None,
    passed=None,
    note="",
):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(
            {
                "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "gate_version": GATE_VERSION,
                "name": name,
                "stage": stage,
                "score": f"{score:.4f}" if score is not None else "",
                "std": f"{std:.4f}" if std is not None else "",
                "delta": f"{delta:+.4f}" if delta is not None else "",
                "minutes": f"{minutes:.1f}" if minutes is not None else "",
                "protocol_scores": json.dumps(protocol_scores, ensure_ascii=False)
                if protocol_scores
                else "",
                "passed": "" if passed is None else int(bool(passed)),
                "note": note,
            }
        )


#: 決定被推翻時，**追加一列**而不是改寫原本那一列。
#: 帳本要能回答「這個決定是什麼時候、因為什麼被翻轉的」，改寫會把那個資訊抹掉。
RETRACTION_STAGE = "retraction"


def read(path=DEFAULT_PATH):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Timer:
    """`with Timer() as t: ...` 之後 `t.minutes`。"""

    def __enter__(self):
        self._t = time.time()
        return self

    def __exit__(self, *exc):
        self.minutes = (time.time() - self._t) / 60.0
        return False


def _cmd_rank(rows):
    scored = []
    for r in rows:
        # 撤回那一列不是實驗（minutes=0），放進排行會變成 inf
        if r.get("stage") == RETRACTION_STAGE:
            continue
        try:
            d = float(r["delta"])
            m = float(r["minutes"])
        except (ValueError, KeyError):
            continue
        if m <= 0:
            continue
        scored.append((d / m * 60 if m > 0 else float("inf"), d, m, r["name"], r["passed"]))
    scored.sort(reverse=True)
    print(f"{'增益/小時':>10s} {'增益':>9s} {'分鐘':>7s}  {'採納':>4s}  名稱")
    for gph, d, m, n, p in scored:
        flag = "✓" if p == "1" else ("✗" if p == "0" else "")
        print(f"{gph:10.4f} {d:+9.4f} {m:7.1f}  {flag:>4s}  {n}")
    if scored:
        print(f"\n共 {len(scored)} 個實驗、{sum(x[2] for x in scored) / 60:.1f} 小時機器時間")


def _cmd_tail(rows, n):
    for r in rows[-n:]:
        print(
            f"{r['date']}  {r['name']:28s} {r['stage']:10s} "
            f"score={r['score']:>7s} delta={r['delta']:>8s} "
            f"min={r['minutes']:>6s} {'✓' if r['passed'] == '1' else ''}"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["rank", "tail", "version"])
    ap.add_argument("n", nargs="?", type=int, default=20)
    ap.add_argument("--path", default=DEFAULT_PATH)
    a = ap.parse_args()
    if a.cmd == "version":
        print(GATE_VERSION)
        return
    rows = read(a.path)
    if not rows:
        print(f"{a.path} 還沒有任何紀錄")
        return
    stale = [r for r in rows if r["gate_version"] != GATE_VERSION]
    if stale:
        print(f"⚠️ {len(stale)} 列是舊 GATE_VERSION 的紀錄，與現在的尺不可比\n")
    (_cmd_rank if a.cmd == "rank" else lambda rs: _cmd_tail(rs, a.n))(rows)


if __name__ == "__main__":
    main()
