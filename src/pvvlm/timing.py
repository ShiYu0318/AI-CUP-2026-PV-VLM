"""輕量計時：知道一次訓練的時間花在哪一段。

    from pvvlm.timing import timed, report, reset

    @timed("counter")
    def _fit_counter(...): ...

    reset(); build(...); print(report())

為什麼需要（RESULTS.md §15.6）
------------------------------
一份提交檔 `tight` 要 40~55 分、`rel` 要 15~20 分，而三份各自從頭訓練。
要讓它變快，**先量時間花在哪**，不要猜——§11.2 與 §14.40 都是
「理由充分就直接動手」然後白燒一輪的例子。

⚠️ 計時是**包含式**的：外層（例如精修器）的時間包含它內部呼叫的切分。
   所以各段加總會大於總時間，報表會另外列出總時間對照。
"""
from __future__ import annotations

import functools
import time
from collections import defaultdict

_T = defaultdict(float)
_N = defaultdict(int)


def timed(label):
    """把函式的耗時累加到 `label` 底下（可重入，巢狀呼叫各算各的）。"""
    def deco(fn):
        @functools.wraps(fn)
        def wrap(*a, **k):
            t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                _T[label] += time.perf_counter() - t0
                _N[label] += 1
        return wrap
    return deco


class span:
    """`with span("inference"): ...` 的區段計時。"""

    def __init__(self, label):
        self.label = label

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        _T[self.label] += time.perf_counter() - self.t0
        _N[self.label] += 1


def reset():
    _T.clear()
    _N.clear()


def snapshot():
    return {k: (_T[k], _N[k]) for k in _T}


def report(total=None):
    rows = sorted(_T.items(), key=lambda kv: -kv[1])
    lines = [f"{'區段':24s} {'秒':>9s} {'分':>7s} {'次數':>5s}"]
    for k, v in rows:
        lines.append(f"{k:24s} {v:9.1f} {v / 60:7.2f} {_N[k]:5d}")
    if total is not None:
        lines.append(f"{'（總時間，牆鐘）':24s} {total:9.1f} {total / 60:7.2f}")
        lines.append("⚠️ 包含式計時：外層包含內層，各段加總會大於總時間。")
    return "\n".join(lines)
