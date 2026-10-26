"""產生提交檔，並用官方 `make_submission.py` 做格式驗證。

    .venv/bin/python scripts/predict.py --check                       # 先確認依賴齊不齊
    .venv/bin/python scripts/predict.py --test-dir test_set --out submission.json

⚠️ 提交格式沒有 confidence 欄位
------------------------------
官方原文：「所有送出的框都計入 Precision 分母，濫送低信心框會拉低分數。」
所以門檻決策必須在這裡做完，而且**只能用離線基準選門檻，不能用 Leaderboard 試**。

⚠️ 空 reason 該筆文字分記 0
--------------------------
`make_submission.py` 的檢查會提醒有幾個異常的 reason 是空的。
本管線對每個異常一定會填一句（最差也是先驗模板），因為
「填一句先驗句」的期望分數是 0.756，「留空」是 0。
"""
from __future__ import annotations

# ⚠️ **必須早於 numpy / torch / cv2 的 import**：固定執行緒數，
#    否則同一份輸入在不同機器負載下會給出不同的數字（RESULTS.md §14.26）。
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse
import csv
import json
import os
import subprocess
import sys
from collections import defaultdict

from pvvlm.dataset import list_indices
from pvvlm.pipeline import Pipeline
from pvvlm.variants import VARIANTS

#: 找不到 gate 的 state 時用的後備變體
FALLBACK_VARIANT = "refine_clf_L3"
STATE_PATH = os.path.join("cache", "loop_state.json")


def production_variant(state_path=STATE_PATH):
    """提交用哪個變體，由 **gate 認定的 production** 決定，不是手寫在這裡。

    ⚠️ 2026-09-23 踩過：`predict.py` 的預設還停在 `classic_L3`，
       而 production 早就換過四次。手動同步遲早會漏，而漏掉的代價是
       「整場比賽用了一個兩天前的管線」——這種錯在提交當天不會有任何徵兆。
    """
    try:
        with open(state_path, encoding="utf-8") as f:
            v = json.load(f).get("production", {}).get("variant")
        if v in VARIANTS:
            return v
    except (OSError, ValueError):
        pass
    return FALLBACK_VARIANT


#: 官方 evaluation kit（2026-10-12 發布）：test_images.csv 與 make_submission.py 都以這裡為準
KIT_DIR = os.environ.get("PVVLM_KIT_DIR", os.path.join("data", "evaluation_kit"))


def load_test_keys(test_dir):
    """回傳提交檔的 key 清單，以及這份清單的來源。

    優先讀官方 kit 的 `test_images.csv`（key 必須與它**完全一致**），其次是測試集資料夾裡的。

    ⚠️ 2026-10-07 實際發布的測試集**沒有附 `test_images.csv`**，只有
       `EO/image/*.jpg` 與 `IR/image/*.jpg`。這時改從資料夾建 key，
       格式照官方 `sample_submission.json`：`test/{EO|IR}/image/<檔名>`。
       這是**推論出來的**格式——若之後拿到官方 csv，以 csv 為準。
    """
    for p in (os.path.join(KIT_DIR, "test_images.csv"), os.path.join(test_dir, "test_images.csv")):
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                return [r["filename"] for r in csv.DictReader(f)], p
    keys = []
    for m in ("EO", "IR"):
        d = os.path.join(test_dir, m, "image")
        if os.path.isdir(d):
            keys += [f"test/{m}/image/{fn}" for fn in sorted(os.listdir(d))
                     if fn.lower().endswith((".jpg", ".jpeg", ".png"))]
    if not keys:
        sys.exit(f"{test_dir} 底下既沒有 test_images.csv，也沒有 EO/IR 影像")
    return keys, None


def image_file(test_dir, key):
    """key → 實際的影像檔路徑。

    ⚠️ **不能**用 `os.path.join(test_dir, key)`：key 的前綴是 `test/`，
       而實際資料夾是 `<test_dir>/EO/image/...`，直接拼會變成
       `<test_dir>/test/EO/image/...`——一個不存在的路徑。
       所以只取 key 裡的模態與檔名，路徑自己組。
    """
    m, _ = parse_key(key)
    return os.path.join(test_dir, m, "image", os.path.basename(key.replace("\\", "/")))


def parse_key(key):
    """'test/EO/image/test_001.jpg' → ('EO', 'test_001')。"""
    parts = key.replace("\\", "/").split("/")
    modality = next((p for p in parts if p in ("EO", "IR")), None)
    stem = os.path.splitext(parts[-1])[0]
    return modality, stem


def check_env():
    ok = True
    for mod in ("cv2", "numpy"):
        try:
            __import__(mod)
            print(f"  ✓ {mod}")
        except ImportError:
            print(f"  ✗ {mod} 缺少")
            ok = False
    try:
        import pvvlm.scoring  # noqa: F401

        print("  ✓ pvvlm（editable 安裝）")
    except ImportError:
        print("  ✗ pvvlm 沒裝：.venv/bin/pip install -e '.[dev]'")
        ok = False
    print("  ✓ 可用變體：" + ", ".join(sorted(VARIANTS)))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只檢查依賴，不跑推論")
    ap.add_argument("--test-dir", default=os.path.join("data", "test_set"))
    ap.add_argument("--train-root", default=os.path.join("data", "train_set"),
                    help="訓練資料（含模板庫）從這裡讀。⚠️ 是**包含** `train/` 的那一層——"
                         "`pvvlm.dataset` 會自己再接 `train/`")
    ap.add_argument("--variant", default=None, choices=sorted(VARIANTS),
                    help="預設 = gate 認定的 production（cache/loop_state.json）")
    ap.add_argument("--note", default="", help="寫進提交紀錄的備註")
    ap.add_argument("--out", default=None,
                    help="預設先寫成 submissions/_pending_*.json，登記時自動改名為編號 sNNN.json"
                         "（AIdea 有未公開的檔名規則，長檔名會被拒收，見 RESULTS.md §15.9）")
    args = ap.parse_args()

    # ⚠️ 環境變數擋 BLAS/OpenMP，這一行擋 torch 與 OpenCV 的執行緒池。
    pvvlm.repro.pin_runtime()

    if args.variant is None:
        args.variant = production_variant()

    # ⚠️ 在**開始時**記下 commit：一份提交要跑將近一小時，
    #    結束時的 HEAD 可能已經不是產生它的那份程式碼。
    try:
        import submissions as _subs

        start_commit = _subs.git_head()
        start_dirty = _subs.git_dirty()
    except Exception as e:  # noqa: BLE001
        # ⚠️ 不能默默關掉登記：2026-10-07 `submissions.py` 被我改壞（函式被誤刪），
        #    這裡吞掉例外，結果提交檔照樣產生、卻既沒登記也沒改名，沒有任何訊息。
        print(f"⚠️⚠️ 提交紀錄模組載入失敗，這次不會登記也不會改名為編號：{e!r}", file=sys.stderr)
        _subs, start_commit, start_dirty = None, "", ""
    import time as _time

    t_start = _time.perf_counter()
    if args.out is None:
        os.makedirs("submissions", exist_ok=True)
        args.out = os.path.join("submissions", f"_pending_{args.variant}_{os.getpid()}.json")

    if args.check:
        print(f"  ✓ 提交會用的變體：{args.variant}"
              f"（{'來自 gate state' if os.path.exists(STATE_PATH) else '後備值'}）")
        sys.exit(0 if check_env() else 1)

    keys, key_src = load_test_keys(args.test_dir)
    print(f"測試影像 {len(keys)} 張（key 來源：{key_src or '由資料夾推得'}）")
    missing = [k for k in keys if not os.path.exists(image_file(args.test_dir, k))]
    if missing:
        sys.exit(f"有 {len(missing)} 個 key 找不到對應影像，例如 {missing[:3]}")

    pipe: Pipeline = VARIANTS[args.variant](
        root=args.train_root, train_indices=set(list_indices(args.train_root))
    )

    # 依 stem 把 EO/IR 配成一對，才能走跨模態規則
    by_stem = defaultdict(dict)
    for k in keys:
        m, stem = parse_key(k)
        if m:
            by_stem[stem][m] = k

    sub = {}
    for stem, mods in sorted(by_stem.items()):
        paths = {m: image_file(args.test_dir, k) for m, k in mods.items()}
        if "EO" in paths and "IR" in paths:
            eo, ir = pipe.predict_pair(paths["EO"], paths["IR"])
            out = {"EO": eo, "IR": ir}
        else:
            # ⚠️ 測試集若不再同 index 配對，這裡自動降級到單模態（L1）
            out = {m: pipe.predict_image(p, m) for m, p in paths.items()}
        for m, k in mods.items():
            sub[k] = [
                {"label": p.label, "points": [[float(x), float(y)] for x, y in p.points],
                 **({"reason": p.reason} if p.reason else {})}
                for p in out[m]
            ]

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False)
    n_obj = sum(len(v) for v in sub.values())
    n_an = sum(1 for v in sub.values() for o in v if o["label"] in ("hotspot", "crack"))
    print(f"已寫出 {args.out}：{len(sub)} 張圖、{n_obj} 個物件（異常 {n_an}）"
          f"、{os.path.getsize(args.out) / 1e6:.2f} MB")

    # 官方 kit 的檢查工具優先；kit 發布前的版本附在訓練集旁（data/train_set/make_submission.py）
    cands = [os.path.join(KIT_DIR, "make_submission.py"),
             os.path.join(args.test_dir, "make_submission.py"),
             os.path.join(args.train_root, "make_submission.py")]
    checker = next((c for c in cands if os.path.exists(c)), None)
    if checker:
        # 沒有官方 csv 時，把本次用的 key 清單寫成 csv 給檢查工具比對
        csv_path = key_src
        if csv_path is None:
            csv_path = os.path.join("cache", "test_images.inferred.csv")
            os.makedirs("cache", exist_ok=True)
            with open(csv_path, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["filename"])
                w.writerows([k] for k in keys)
        print("\n官方格式檢查：")
        # ⚠️ 用絕對路徑。`cwd` 之下傳相對路徑會被疊成兩層（2026-09-23 踩過）。
        r = subprocess.run(
            [sys.executable, os.path.abspath(checker), "--check", os.path.abspath(args.out),
             "--test-images", os.path.abspath(csv_path)],
            cwd=os.path.dirname(os.path.abspath(checker)), check=False,
        )
        if key_src is None:
            print("  ⚠️ 比對的是**由資料夾推得**的 key 清單，不是官方 test_images.csv")
        if r.returncode == 0 and _subs is not None and not os.environ.get("PVVLM_NO_REGISTER"):
            # ⚠️ 登記失敗**絕不能**讓提交失敗——提交檔此時已經寫好了
            try:
                rid = _subs.record(
                    args.out, args.variant, start_commit, git_dirty=start_dirty,
                    total_min=(_time.perf_counter() - t_start) / 60,
                    format_check=f"✓（{len(sub)}/{len(keys)}）",
                    key_source="官方 test_images.csv" if key_src else "由資料夾推得（官方未附 test_images.csv）",
                    # ⚠️ 讀的是哪一份測試資料也是出處：正規化過的與原始的會給出不同的提交檔
                    note=(f"測試資料：{args.test_dir}。" + args.note).strip(),
                )
                print(f"\n要上傳的檔案：{_subs.id_filename(rid)}")
                print(f"已登記為 {rid}。上傳後用這行補上 LB 分數：\n"
                      f"  .venv/bin/python scripts/submissions.py lb {rid} <分數>")
            except Exception as e:  # noqa: BLE001
                print(f"\n⚠️ 提交紀錄登記失敗（提交檔本身沒問題）：{e}")
        sys.exit(r.returncode)
    print("\n⚠️ 找不到 make_submission.py，跳過官方格式檢查。送出前務必自己跑一次。")


if __name__ == "__main__":
    main()
