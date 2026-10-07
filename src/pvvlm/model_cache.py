"""訓練好的管線存到硬碟：同一個變體、程式碼沒變，就只做推論。

為什麼需要（RESULTS.md §15.6）
------------------------------
`predict.py` 每次都在完整訓練集上從頭訓練。`tight` 一份要 40~55 分，
而格式出錯要重產、截止前重送最終版、同一組模型比較不同門檻，
都會把同一個訓練重做一遍。

快取鍵（任何一項變了就重訓）
----------------------------
1. 變體名、seed、訓練資料指紋（index 清單）
2. `pvvlm.repro.THREADS`——數值結果依賴執行緒數（§14.26）
3. Python 與 torch 版本——pickle 跨版本不保證可讀
4. **`src/pvvlm/` 裡 `variants.py` 以外的所有原始碼**（整份雜湊）
5. **`variants.py` 中這個變體實際用到的部分**：沿著名稱引用遞迴追蹤
   建構函式 → 它呼叫的 `_fit_*` → 它們用到的常數……

⚠️ 第 4、5 項的取捨：
   - 只用整個 `src/` 的雜湊最安全，但迴圈幾乎每輪都在 `variants.py`
     新增變體——**每加一個新變體，所有已存的模型就全部失效**，快取形同虛設。
   - 反過來，鍵若漏掉依賴就會**靜悄悄地用到舊模型**，
     而那正是這個專案一再踩到的那種錯（§13.4、§14.4、§14.35、§14.42）。
   → 所以 `variants.py` 以外**整份**納入（絕不漏），
     只有 `variants.py` 做精確追蹤。唯一追不到的是「用字串間接取用」
     （例如在建構函式裡查 `VARIANTS[...]`）——目前沒有任何變體這樣做，
     而 `tests/test_model_cache.py` 釘住了追蹤的行為。
   → 拿不準時用 `--rebuild` 強制重訓。
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import platform
import sys
import time
import types

CACHE_DIR = os.path.join("cache", "models")
_SRC = os.path.dirname(os.path.abspath(__file__))


def _sha(*parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8") if isinstance(p, str) else p)
        h.update(b"\0")
    return h.hexdigest()


def src_fingerprint(exclude=("variants.py",)):
    """`src/pvvlm/` 裡除了 `exclude` 以外所有 .py 的內容雜湊。"""
    parts = []
    for dirpath, _, files in os.walk(_SRC):
        if "__pycache__" in dirpath:
            continue
        for fn in sorted(files):
            if fn.endswith(".py") and fn not in exclude:
                p = os.path.join(dirpath, fn)
                with open(p, "rb") as f:
                    parts.append(os.path.relpath(p, _SRC) + "\n")
                    parts.append(f.read())
    return _sha(*parts)


def _code_names(code):
    """一個 code object 與它巢狀的 code object 引用到的全域名稱。"""
    names = set(code.co_names)
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            names |= _code_names(c)
    return names


def builder_fingerprint(builder):
    """`builder` 在它所屬模組裡**遞迴用到**的函式原始碼與常數。

    只追同一個模組（`variants.py`）裡的名稱——其他模組已經由
    `src_fingerprint` 整份涵蓋。
    """
    mod = sys.modules[builder.__module__]
    seen, parts, todo = set(), [], [builder]
    while todo:
        fn = todo.pop()
        if fn in seen:
            continue
        seen.add(fn)
        parts.append(inspect.getsource(fn))
        for name in sorted(_code_names(fn.__code__)):
            obj = getattr(mod, name, None)
            if obj is None:
                continue
            if inspect.isfunction(obj):
                if obj.__module__ == mod.__name__:
                    todo.append(obj)
            elif not inspect.ismodule(obj) and not inspect.isclass(obj) \
                    and not callable(obj):
                # 模組層級的常數（數字、字串、tuple、dict…）
                parts.append(f"{name}={obj!r}")
    return _sha(*sorted(parts))


def train_fingerprint(train_indices):
    idx = sorted(train_indices)
    return _sha(str(len(idx)), *idx)


def cache_key(variant, builder, train_indices, seed=0):
    from . import repro

    try:
        import torch

        tv = torch.__version__
    except ImportError:
        tv = "none"
    meta = {
        "variant": variant, "seed": seed, "threads": repro.THREADS,
        "python": platform.python_version(), "torch": tv,
        "src": src_fingerprint(), "builder": builder_fingerprint(builder),
        "train": train_fingerprint(train_indices),
    }
    return _sha(json.dumps(meta, sort_keys=True))[:16], meta


def _clear_memo(pipe):
    """存檔前清掉切分快取——裡面是整個訓練集的切分結果，與推論無關。"""
    c = getattr(getattr(pipe, "segment", None), "cache", None)
    if isinstance(c, dict):
        c.clear()


def load_or_build(variant, builder, root, train_indices, seed=0, rebuild=False,
                  use_cache=True, log=print):
    """回傳 (pipeline, info)。info 記錄是否命中、鍵、路徑與建構秒數。"""
    key, meta = cache_key(variant, builder, train_indices, seed)
    path = os.path.join(CACHE_DIR, f"{variant}__{key}.pkl")
    info = {"hit": False, "key": key, "path": path, "seconds": 0.0, "meta": meta}
    if use_cache and not rebuild and os.path.exists(path):
        try:
            import cloudpickle

            t0 = time.perf_counter()
            with open(path, "rb") as f:
                pipe = cloudpickle.load(f)
            info.update(hit=True, seconds=time.perf_counter() - t0)
            log(f"模型快取命中：{path}（載入 {info['seconds']:.1f} 秒）")
            return pipe, info
        except Exception as e:  # noqa: BLE001
            log(f"⚠️ 快取讀取失敗，改為重訓：{e}")
    t0 = time.perf_counter()
    pipe = builder(root=root, train_indices=set(train_indices), seed=seed)
    info["seconds"] = time.perf_counter() - t0
    if use_cache:
        try:
            import cloudpickle

            _clear_memo(pipe)
            os.makedirs(CACHE_DIR, exist_ok=True)
            tmp = path + ".tmp"
            with open(tmp, "wb") as f:
                cloudpickle.dump(pipe, f)
            # ⚠️ 先寫暫存檔再改名：中途被打斷不會留下半個壞檔
            os.replace(tmp, path)
            with open(path[:-4] + ".json", "w", encoding="utf-8") as f:
                json.dump({**meta, "build_seconds": info["seconds"]}, f,
                          ensure_ascii=False, indent=2)
            log(f"已存入模型快取：{path}（建構 {info['seconds'] / 60:.1f} 分）")
        except Exception as e:  # noqa: BLE001
            log(f"⚠️ 模型快取寫入失敗（不影響這次提交）：{e}")
    return pipe, info
