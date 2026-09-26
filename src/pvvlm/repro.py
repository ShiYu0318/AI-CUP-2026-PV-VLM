"""把量測固定成**可重現**的：import 這個模組就會鎖住執行緒數。

為什麼需要它（RESULTS.md §14.26）
---------------------------------
同一個變體、同一組 seed、兩個行程，整族平均差了 **0.00105**：

    存檔（80.6 分，機器忙）   整族 0.71902   crack F .95464   hotspot F .83515
    重跑（49.7 分，機器閒）   整族 0.72007   crack F .95689   hotspot F .83879

那個量級與 FLOOR（0.0015）相同，也就是說
**`+0.0016` 的採納與 `+0.0014` 的否決都落在雜訊內。**

機制：執行緒數與排程隨機器負載改變 → OpenMP / torch 的**歸約順序**改變
→ 浮點結果有微差 → 邊界上的分類翻面。
（另一對變體在負載相近的兩次跑之間逐位元相同，正是因為排程碰巧一致。）

⚠️ 修法**不是把 FLOOR 調高**——那會讓真實的 +0.001 永遠拿不到。
   修法是**固定執行緒數**，讓歸約順序變成決定性的。

⚠️ 設成 1 太慢。固定成一個**數值**就夠了：
   OpenMP 的歸約順序在固定執行緒數下是決定性的，不需要單執行緒。

⚠️ 環境變數必須在 **numpy / torch / cv2 被 import 之前**設好，
   所以這個模組只依賴 `os`，而且要當成呼叫端的**第一個** import。
"""
from __future__ import annotations

import os

#: 固定的執行緒數。改這個值等於換一把尺——要 bump GATE_VERSION。
THREADS = "4"

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_var, THREADS)
# ⚠️ cuBLAS 的決定性工作區（有 GPU 時才有效，設了不會壞）
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def pin_runtime():
    """鎖住 torch 與 OpenCV 的執行緒數。**要在 import 之後呼叫。**

    環境變數擋的是 BLAS/OpenMP，這裡擋的是那兩個自己管執行緒池的函式庫。
    """
    try:
        import torch

        torch.set_num_threads(int(THREADS))
        torch.set_num_interop_threads(1)
    except (ImportError, RuntimeError):
        # set_num_interop_threads 只能在平行工作啟動前呼叫一次，重複呼叫會丟 RuntimeError
        pass
    try:
        import cv2

        cv2.setNumThreads(int(THREADS))
    except ImportError:
        pass
