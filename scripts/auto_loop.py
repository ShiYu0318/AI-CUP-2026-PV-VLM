"""無人值守的實驗迴圈：跑 → 用誠實協定 gate → 記錄 → commit → 跑下一個。

    .venv/bin/python scripts/auto_loop.py --queue classic_floor,classic_L1,classic_L3
    .venv/bin/python scripts/auto_loop.py --queue-file cache/queue.txt --folds 4
    .venv/bin/python scripts/auto_loop.py --status

**為什麼要有這支**：瓶頸不是方法，是**迭代速度**。
每個實驗都要人在旁邊等結果、決定下一步，一天只能推進兩三個。
這支把「跑 → 評估 → 記錄 → 提交」變成一個佇列，整夜自己推進。

設計上的四個刻意選擇
====================

**1. gate 用 `scripts/evaluate.py` 的整族協定，不是變體自己報的數字。**
官方 evaluation kit 還沒公布（docs/01 §5.2），單一協定上的排名不可信。
採納條件是**兩條同時成立**：

    (a) 整族平均比 production 高出至少 FLOOR
    (b) 至少 MIN_WINS 把尺上**沒有顯著變差**

只看 (a) 會讓「在某一把尺上暴衝、其他把尺都退步」的變體通過——
那通常是對某個協定假設的特化，換尺就崩。

⚠️ **(b) 的「變差」必須帶雜訊容忍，否則規則會系統性拒絕好的改動。**
2026-09-23 踩過：`refine_clf_L3` 的整族平均是 +0.0042（2.8×FLOOR），
但在兩把尺上分別掉了 **0.0006（0.13σ）** 與 **0.0086（0.26σ）**——
兩個都遠小於各自的折間標準差，卻都被算成「輸」，於是 4/6 被拒。
中性的改動在六把尺上「至少輸兩把」的機率超過一半，
所以零容忍的版本拒絕好改動與拒絕壞改動的機率差不多，等於在擲硬幣。
現在的判定是 `delta_k >= -std_k`（`std_k` 是該協定自己的折間標準差）。

⚠️ 這條規則是**因為一個我預期會通過的變體被拒才發現的**，所以要特別說清楚
   為什麼不是事後合理化：零容忍版本的缺陷與候選好壞無關——
   `xseg_clf_L3` 當初是 5/6 通過（也輸了一把），
   `refine_clf_L3` 是 4/6，差別是運氣不是品質。

**2. GATE_VERSION 不符就作廢 production，不是繼續比。**
真實踩過的坑（AI-CUP-2026-GO）：管線換了、gate 也換了，但 state 裡的
production 還是舊尺的數字，下一個實驗拿新尺的分數去比舊尺的基準，
**假性通過 +0.008**——而那 0.008 只是換了評分標準，不是模型變好。
文件擋不住這種錯，機制可以。本專案在官方 kit 公布時一定會 bump 版本。

**3. FLOOR：改進小於門檻就不算贏。**
2026-09-22 量到切分 seed 的標準差是 **0.0003**，故 FLOOR = 0.0005。
⚠️ 但這個數字**天生偏小**——k-fold 下每個 index 恰好進一次驗證折，
pooled 分數幾乎與 seed 無關。**訓練式變體會多一份初始化雜訊**，
加入第一個會訓練的變體時必須用它自己的訓練 seed 重跑 `--calibrate`。

**3b. 每個決定都記下「當時用的 FLOOR」，而且 FLOOR 一改就能機械地重判。**
2026-09-23 踩過：FLOOR 的註解裡本來就寫著「訓練式變體要用自己的 seed 重量」，
但那句話在加入第一個訓練式變體時**沒有被執行**，於是一個 +0.0005 的雜訊被採納。
教訓不是「下次要記得」——是**警告要綁在會執行的程式碼上**。
所以現在每一列 history 都存 `floor`，而 `--recheck` 會用現行 FLOOR
重跑所有判定並列出會翻轉的決定。

**4. 每個結果都 commit。**
實驗紀錄留在本機 `docs/`（不進 repo），但**程式碼的變更要有版本**，
否則「這個分數是哪一版程式跑出來的」在兩週後就答不出來了。
`--no-commit` 可以關掉。
"""
from __future__ import annotations

# ⚠️ **必須早於 numpy / torch / cv2 的 import**：固定執行緒數，
#    否則同一份輸入在不同機器負載下會給出不同的數字（RESULTS.md §14.26）。
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pvvlm import experiment_log as xlog
from pvvlm.scoring import PROTOCOL_FAMILY
from pvvlm.variants import VARIANTS

STATE_PATH = os.path.join("cache", "loop_state.json")
#: 2026-09-23 用 `--calibrate grid_clf --calibrate-runs 4 --calibrate-what clf --folds 4`
#: 量到的**分類器 seed** 標準差是 **0.0008**，故 FLOOR = 2×std = **0.0015**。
#:
#:     切分 seed 的標準差   0.0003（classic_floor，6 個 seed）
#:     分類器 seed 的標準差 0.0008（grid_clf，4 個 seed）← 大 2.7 倍
#:
#: ⚠️ 切分 seed 的數字**天生偏小**：k-fold 下每個 index 恰好進一次驗證折，
#:    pooled 分數本來就幾乎與它無關。訓練式變體真正的雜訊來自**權重初始化**。
#:    用 0.0005 去 gate 一個訓練模型會放行雜訊——**2026-09-23 真的放行了一個**
#:    （`xseg_nb_clf_L3` 的 +0.0005 剛好等於舊 FLOOR，見 RESULTS.md）。
#: 🔴 **2026-09-27 改用成對校準（§14.31）。**
#:
#:     絕對分數的 clf-seed std   0.0016（count_rows_rel_L3、4 個 seed、v3）→ 2×std = 0.0032
#:     **成對差**的 clf-seed std 0.0006（同一組 seed 上量基準與候選）→ 2×std = **0.0011**
#:
#: ⚠️ gate 判定是 `variant@seed − baseline@seed`，一個**成對**統計量。
#:    絕對分數的變異裡有一大塊是「這組初始化剛好比較好」，那是**兩邊共用**的，
#:    相減就抵銷了（實例：seed 1 基準 0.7171、候選 0.7178，離群是共用的）。
#:    拿絕對 std 當 FLOOR 會**過度保守**——而過度保守與過度寬鬆一樣會做錯決定，
#:    只是它**不留痕跡**：被永久擋掉的真實增益不會出現在任何一列紀錄裡。
#:
#: ⚠️ 這個 0.0006 是用**一個**變體量的（`count_rows_rel_e2eir_L3`）。
#:    不同機制對 seed 的敏感度不同——邊界案例（delta 落在 0.0011~0.003）
#:    採納前要用 `--calibrate-delta` 針對那個變體自己量一次。
DEFAULT_FLOOR = 0.0011
#: 六把尺裡至少要有幾把不變差
DEFAULT_MIN_WINS = 5


def load_state(path=STATE_PATH):
    if not os.path.exists(path):
        return {"gate_version": xlog.GATE_VERSION, "production": None, "history": []}
    with open(path, encoding="utf-8") as f:
        st = json.load(f)
    if st.get("gate_version") != xlog.GATE_VERSION:
        print(
            f"⚠️ GATE_VERSION 從 {st.get('gate_version')} 換成 {xlog.GATE_VERSION}。"
            f"\n   舊的 production 基準（{st.get('production', {}).get('score') if st.get('production') else None}）"
            f"與新尺不可比，**作廢**。下一個變體會重新建立基準。"
        )
        st = {"gate_version": xlog.GATE_VERSION, "production": None, "history": st.get("history", [])}
    return st


def save_state(st, path=STATE_PATH):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=2)


def run_variant(variant, folds, limit, text, root, seed=42, clf_seed=0, out=None):
    """跑一個變體並回傳它的評測結果。

    ⚠️ `out` 預設是 `cache/eval_<variant>.json`——那是 gate 的**正式基準檔**，
       `--pending` 與逐協定比較都讀它。
       **非 gate 的跑（例如換 seed 的校準）一定要給 `out`**，否則會把正式檔
       覆寫成別的 seed 的結果，而且不會有任何徵兆。
       （2026-09-28 真的發生過：校準跑完之後 `eval_count_rows_rel_L3.json`
       變成 clf-seed 3 的內容，害一次上界比較拿錯了對照組。）
    """
    out = out or os.path.join("cache", f"eval_{variant}.json")
    cmd = [
        sys.executable,
        os.path.join("scripts", "evaluate.py"),
        "--variant", variant,
        "--folds", str(folds),
        "--text", text,
        "--root", root,
        "--json", out,
        "--seed", str(seed),
        "--clf-seed", str(clf_seed),
        # 迴圈自己會寫一列（含 delta 與 passed），讓 evaluate 也寫會變成重複紀錄
        "--no-log",
    ]
    if limit:
        cmd += ["--limit", str(limit)]
    log = os.path.join("cache", f"loop_{variant}.log")
    os.makedirs("cache", exist_ok=True)
    with open(log, "w", encoding="utf-8") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if p.returncode != 0 or not os.path.exists(out):
        return None, log
    with open(out, encoding="utf-8") as f:
        return json.load(f), log


def data_key(folds, limit, text, root):
    """量測設定的指紋。改了它就等於換了一把尺，舊基準不可比。

    ⚠️ 真實會踩到的坑：拿 `--limit 60` 的冒煙測試分數當 production，
       下一個變體用全資料集跑，**憑空多出 +0.02** ——
       那只是資料子集不同，不是模型變好。
    """
    from pvvlm.scene import DEFAULT_SPLIT, DEFAULT_TAU

    # ⚠️ 切法也是尺的一部分：依編號切與場景分組切的分數不可互比（§15.5）
    return (f"folds={folds},limit={limit or 'all'},text={text},root={root},"
            f"split={DEFAULT_SPLIT}{DEFAULT_TAU:.2f}")


def gate(result, production, floor, min_wins, key=None):
    """回傳 (passed, delta, wins, reason)。"""
    score = result["family_mean_total"]
    if production is None:
        return True, None, None, "建立基準（沒有 production 可比）"
    if key is not None and production.get("data_key") not in (None, key):
        return True, None, None, (
            f"量測設定從 {production['data_key']} 換成 {key}，"
            f"舊基準不可比 → 重新建立基準"
        )
    base = production["score"]
    delta = score - base
    # 「沒有顯著變差」＝ 掉幅不超過該協定自己的折間標準差。
    # 零容忍會把雜訊級的移動算成輸，見模組說明的 ⚠️。
    stds = result.get("per_protocol_std") or {}
    wins = 0
    for p in PROTOCOL_FAMILY:
        d = result["per_protocol"][p.name] - production["per_protocol"][p.name]
        tol = float(stds.get(p.name, 0.0))
        if d >= -tol - 1e-9:
            wins += 1
    if delta < floor:
        return False, delta, wins, f"整族平均 {delta:+.4f} < FLOOR {floor:.4f}"
    if wins < min_wins:
        return (False, delta, wins,
                f"只在 {wins}/{len(PROTOCOL_FAMILY)} 把尺上沒有顯著變差（需要 {min_wins}）")
    return True, delta, wins, f"{delta:+.4f}、{wins}/{len(PROTOCOL_FAMILY)} 把尺沒有顯著變差"


def commit(message, no_commit):
    if no_commit:
        return
    subprocess.run(["git", "add", "-A"], check=False)
    r = subprocess.run(["git", "diff", "--cached", "--quiet"], check=False)
    if r.returncode == 0:
        return  # 沒有變更
    subprocess.run(["git", "commit", "-q", "-m", message], check=False)


def calibrate(variant, runs, folds, limit, text, root, what="clf"):
    """量雜訊地板，FLOOR 該設多少由這個決定。

    ⚠️ **換的是 seed，不是重跑同一個設定。** 重跑同一個 seed 的標準差恆為 0。

    ⚠️ 而且**要換對的那個 seed**。切分 seed 的變異只有 0.0003——
    k-fold 下每個 index 恰好進一次驗證折，pooled 分數本來就幾乎與它無關。
    訓練式變體真正的雜訊來自**權重初始化**，要換 `--clf-seed` 才量得到。
    `--calibrate-what {split,clf}` 選要換哪一個；含分類器的變體一律用 `clf`。
    """
    vals = measure_seeds(variant, runs, folds, limit, text, root, what)
    if len(vals) < 2:
        print("樣本不足，無法估標準差")
        return
    xs = [v for _, v in sorted(vals.items())]
    std = statistics.pstdev(xs)
    print(f"\n{variant}：平均 {statistics.fmean(xs):.4f}、標準差 {std:.4f}（{len(xs)} 次）")
    print(f"→ 這是**絕對分數**在不同 seed 間的 std = {std:.4f}")
    print("\n⚠️ **不要直接把 2×std 當成 FLOOR。** gate 做的是**成對比較**"
          "（variant@seed0 vs baseline@seed0），\n"
          "   量測已經是決定性的（§14.27），所以那個成對差沒有量測雜訊。\n"
          "   seed 之間的變異在相減時大部分會抵銷——**用絕對分數的 std 當 FLOOR 會過度保守**。\n"
          "   → 正確的門檻用 `--calibrate-delta <variant>` 量：**成對差**在不同 seed 間的 std。")


def measure_seeds(variant, runs, folds, limit, text, root, what="clf"):
    """在 runs 個 seed 上量同一個變體，回傳 {seed: 整族平均}，並存檔。

    ⚠️ `run_variant` 每次都覆寫 `cache/eval_<variant>.json`，
       所以逐 seed 的結果**必須另外存**，否則跑完就只剩最後一個 seed 的。
       （第一版就是這樣，害得成對校準得重跑整組。）
    """
    out = os.path.join("cache", f"calib_{variant}_{what}.json")
    vals = {}
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            vals = {int(k): v for k, v in json.load(f).get("scores", {}).items()}
        if vals:
            print(f"  （沿用 {out} 裡已量過的 seed：{sorted(vals)}）")
    for k in range(runs):
        if k in vals:
            print(f"  {what}-seed {k}：{vals[k]:.4f}（快取）")
            continue
        kw = {"seed": 42 + k} if what == "split" else {"clf_seed": k}
        # ⚠️ 寫到 seed 專屬的檔名，**不要碰 gate 的正式基準檔**（見 run_variant）
        kw["out"] = os.path.join("cache", f"calibrun_{variant}_{what}{k}.json")
        res, log = run_variant(variant, folds, limit, text, root, **kw)
        if res is None:
            print(f"  {what}-seed {k} 失敗，見 {log}")
            continue
        vals[k] = res["family_mean_total"]
        print(f"  {what}-seed {k}：{vals[k]:.4f}")
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"variant": variant, "what": what, "folds": folds,
                       "gate_version": xlog.GATE_VERSION,
                       "scores": {str(a): b for a, b in vals.items()}}, f,
                      ensure_ascii=False, indent=2)
    return vals


def calibrate_delta(variant, baseline, runs, folds, limit, text, root, what="clf"):
    """**成對**校準：在同一組 seed 上量基準與候選，回報**差**的平均與 std。

    為什麼這才是對的（RESULTS.md §14.31）
    --------------------------------------
    gate 判定用的是 `variant@seed0 − baseline@seed0`，是一個**成對**統計量。
    絕對分數在 seed 之間的 std 是 0.0016，但那裡面包含
    「這組權重初始化剛好比較好」這種**兩邊共用**的成分——相減就抵銷了。

    拿絕對 std 當 FLOOR 會**過度保守**：0.0032 的門檻會把最近每一個
    真實候選（+0.0003~+0.0016）全部擋掉，而其中有些可能是真的。

    成對差的 std 問的是對的問題：**這個效果換一組 seed 還在嗎。**
    """
    print(f"成對校準：{variant} vs {baseline}（{what}-seed 0..{runs - 1}）\n")
    print(f"基準 {baseline}：")
    b = measure_seeds(baseline, runs, folds, limit, text, root, what)
    print(f"\n候選 {variant}：")
    v = measure_seeds(variant, runs, folds, limit, text, root, what)
    common = sorted(set(b) & set(v))
    if len(common) < 2:
        print("\n共同的 seed 不足兩個，無法估成對差的 std")
        return
    deltas = [v[k] - b[k] for k in common]
    print(f"\n{'seed':>6s} {'基準':>9s} {'候選':>9s} {'差':>10s}")
    for k, d in zip(common, deltas):
        print(f"{k:6d} {b[k]:9.4f} {v[k]:9.4f} {d:+10.4f}")
    m, sd = statistics.fmean(deltas), statistics.pstdev(deltas)
    print(f"\n成對差：平均 {m:+.4f}、標準差 {sd:.4f}（{len(deltas)} 個 seed）")
    print(f"→ **FLOOR 應該設 2×成對 std = {2 * sd:.4f}**")
    print(f"   對照：絕對分數的 std 給出的 {2 * statistics.pstdev([b[k] for k in common]):.4f}"
          "（過度保守，見 docstring）")
    if m - 2 * sd > 0:
        print(f"   ⚠️ 平均差 {m:+.4f} 減去 2×std 之後仍為正 → 這個效果在換 seed 之後還在。")
    else:
        print(f"   ⚠️ 平均差 {m:+.4f} 的 2σ 區間涵蓋 0 → **這個效果換 seed 之後不保證存在**。")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default="data/train_set")
    ap.add_argument("--queue", default="", help="逗號分隔的變體名")
    ap.add_argument("--queue-file", default=None, help="一行一個變體名（# 開頭是註解）")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--text", choices=["bigram", "char", "bert", "none"], default="bigram")
    ap.add_argument("--floor", type=float, default=DEFAULT_FLOOR)
    ap.add_argument("--min-wins", type=int, default=DEFAULT_MIN_WINS)
    ap.add_argument("--no-commit", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--adopt", default=None, metavar="VARIANT",
                    help="明確採納一個**沒有通過 FLOOR** 的變體，必須同時給 --reason。"
                         "⚠️ 這是後門，只能用在『修正正確性』的改動上——"
                         "分數持平但管線更正確時，採納是對的；"
                         "但『我覺得它應該有用』不是理由。每次使用都會留下紀錄。")
    ap.add_argument("--reason", default=None,
                    help="`--adopt` / `--rebaseline` 的理由，會寫進 state 與實驗帳本")
    ap.add_argument("--rebaseline", default=None, metavar="JSON",
                    help="**production 的程式碼改了**之後，用重量的結果更新基準，"
                         "必須同時給 --reason。⚠️ 只能用在**同一個變體**的重量上——"
                         "基準必須反映現行程式碼，否則下一個變體會被拿去跟一個"
                         "已經不存在的版本比。這不是採納新變體（那是 --adopt）。")
    ap.add_argument("--pending", action="store_true",
                    help="列出「只在 macro 族或只在 micro 族通過」的候選。"
                         "⚠️ 官方用哪一族未知，gate 對兩族等權平均，"
                         "所以會系統性擋掉只幫一族的改動——這是不確定下的正確行為，"
                         "但官方 kit 一公布就該立刻重新評估這份清單")
    ap.add_argument("--recheck", action="store_true",
                    help="用現行 FLOOR 重判所有歷史決定，列出會翻轉的那些")
    ap.add_argument("--calibrate", default=None, metavar="VARIANT")
    ap.add_argument("--calibrate-runs", type=int, default=4)
    ap.add_argument("--calibrate-what", choices=["split", "clf"], default="clf",
                    help="換哪一個 seed。含分類器的變體一律用 clf")
    ap.add_argument("--calibrate-delta", default=None, metavar="VARIANT",
                    help="**成對**校準：在同一組 seed 上量現行 production 與這個候選，"
                         "回報**差**的平均與 std。⚠️ 這才是 FLOOR 該用的統計量——"
                         "gate 判定本身就是成對的，用絕對分數的 std 會過度保守（§14.31）。")
    args = ap.parse_args()

    st = load_state()

    if args.status:
        prod = st.get("production")
        print(f"GATE_VERSION = {xlog.GATE_VERSION}")
        print(f"FLOOR        = {args.floor}  (2×std of the classifier seed)")
        if prod:
            print(f"production   = {prod['variant']}  {prod['score']:.4f}")
            print(f"量測設定     = {prod.get('data_key', '（舊紀錄，未記）')}")
            for p in PROTOCOL_FAMILY:
                print(f"    {p.name:26s} {prod['per_protocol'][p.name]:.4f}")
        else:
            print("production   = 尚未建立")
        print(f"\n已跑過 {len(st.get('history', []))} 個變體")
        for h in st.get("history", [])[-10:]:
            print(f"  {h['date']}  {h['variant']:20s} {h['score']:.4f}  {'✓' if h['passed'] else '✗'}  {h['reason']}")
        print(f"\n可用變體：{', '.join(sorted(VARIANTS))}")
        return

    if args.adopt:
        if not args.reason:
            sys.exit("--adopt 必須同時給 --reason：沒有理由的採納就是在繞過 gate")
        f = os.path.join("cache", f"eval_{args.adopt}.json")
        if not os.path.exists(f):
            sys.exit(f"找不到 {f}——要先量過才能採納")
        with open(f, encoding="utf-8") as fh:
            res = json.load(fh)
        prod = st.get("production") or {}
        delta = res["family_mean_total"] - prod.get("score", 0.0)
        st["production"] = {
            "variant": args.adopt,
            "score": res["family_mean_total"],
            "per_protocol": res["per_protocol"],
            "data_key": data_key(args.folds, args.limit, args.text, args.root),
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "manual": True,
            "reason": args.reason,
        }
        st.setdefault("history", []).append({
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "variant": args.adopt, "score": res["family_mean_total"],
            "passed": True, "reason": f"⚠️ 手動採納（未過 FLOOR）：{args.reason}",
            "minutes": res.get("minutes", 0.0), "floor": args.floor,
            "delta": delta, "wins": None, "vs": prod.get("variant"), "manual": True,
        })
        save_state(st)
        xlog.append(name=args.adopt, stage="manual_adopt",
                    score=res["family_mean_total"], delta=delta,
                    minutes=res.get("minutes", 0.0), passed=True,
                    note=f"手動採納（未過 FLOOR）：{args.reason}")
        print(f"已採納 {args.adopt}（{res['family_mean_total']:.4f}、{delta:+.4f}）")
        print(f"理由：{args.reason}")
        print("⚠️ 這筆在 state 與帳本裡都標了 manual，`--recheck` 不會動它。")
        return

    if args.rebaseline:
        if not args.reason:
            sys.exit("--rebaseline 必須同時給 --reason：沒有理由地改基準就是在竄改對照組")
        if not os.path.exists(args.rebaseline):
            sys.exit(f"找不到 {args.rebaseline}")
        with open(args.rebaseline, encoding="utf-8") as fh:
            res = json.load(fh)
        prod = st.get("production") or {}
        if res["variant"] != prod.get("variant"):
            sys.exit(
                f"⚠️ 這份量測是 `{res['variant']}`，但現行 production 是 "
                f"`{prod.get('variant')}`。`--rebaseline` 只能用在**同一個變體**"
                "因程式碼修正而重量的情形；要換變體請用 `--adopt`。"
            )
        dk = data_key(args.folds, args.limit, args.text, args.root)
        if prod.get("data_key") and prod["data_key"] != dk:
            sys.exit(f"⚠️ 量測設定不同（舊 {prod['data_key']} / 新 {dk}），不能直接取代")
        old = prod.get("score", 0.0)
        delta = res["family_mean_total"] - old
        st["production"] = {
            **prod,
            "score": res["family_mean_total"],
            "per_protocol": res["per_protocol"],
            "data_key": dk,
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "rebaselined": True,
            "rebaseline_reason": args.reason,
        }
        st.setdefault("history", []).append({
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "variant": res["variant"], "score": res["family_mean_total"],
            "passed": True, "reason": f"⚠️ 重新校準基準：{args.reason}",
            "minutes": res.get("minutes", 0.0), "floor": args.floor,
            "delta": delta, "wins": None, "vs": prod.get("variant"),
            "rebaseline": True,
        })
        save_state(st)
        xlog.append(name=res["variant"], stage="rebaseline",
                    score=res["family_mean_total"], delta=delta,
                    minutes=res.get("minutes", 0.0), passed=True,
                    note=f"重新校準基準：{args.reason}")
        print(f"基準已更新：{res['variant']}  {old:.4f} → "
              f"{res['family_mean_total']:.4f}（{delta:+.4f}）")
        print(f"理由：{args.reason}")
        return

    if args.pending:
        import glob as _glob

        prod = st.get("production")
        if not prod:
            print("還沒有 production，無從比較")
            return
        macro = [p.name for p in PROTOCOL_FAMILY if "macro" in p.name]
        micro = [p.name for p in PROTOCOL_FAMILY if "micro" in p.name]
        rows = []
        for f in sorted(_glob.glob(os.path.join("cache", "eval_*.json"))):
            with open(f, encoding="utf-8") as fh:
                r = json.load(fh)
            name = r.get("variant")
            if not name or name == prod["variant"]:
                continue
            pp, bp = r.get("per_protocol", {}), prod["per_protocol"]
            if not all(k in pp for k in bp):
                continue
            dm = sum(pp[k] - bp[k] for k in macro) / len(macro)
            du = sum(pp[k] - bp[k] for k in micro) / len(micro)
            dt = r["family_mean_total"] - prod["score"]
            if dt < args.floor and (dm >= args.floor or du >= args.floor):
                rows.append((dm, du, dt, name))
        print(f"production = {prod['variant']} ({prod['score']:.4f})、FLOOR = {args.floor}\n")
        if not rows:
            print("沒有「只在單一族通過」的候選。")
            return
        print("⚠️ 以下候選被整族平均擋下，但在**單一族**上超過 FLOOR：\n")
        print(f"{'Δmacro':>9s} {'Δmicro':>9s} {'Δ整族':>9s}  變體")
        for dm, du, dt, name in sorted(rows, reverse=True):
            print(f"{dm:+9.4f} {du:+9.4f} {dt:+9.4f}  {name}")
        print("\n官方 evaluation kit 公布後：確認是哪一族，"
              "再把對應的候選重新送 gate（協定族要先縮到官方那一族）。")
        return

    if args.recheck:
        flips = []
        for h in st.get("history", []):
            d = h.get("delta")
            if d is None:
                continue
            would = d >= args.floor and (h.get("wins") or 0) >= args.min_wins
            if would != bool(h["passed"]):
                flips.append((h, would))
        print(f"現行 FLOOR = {args.floor}、MIN_WINS = {args.min_wins}")
        if not flips:
            print("所有歷史決定在現行門檻下維持不變 ✓")
        else:
            print(f"⚠️ {len(flips)} 個決定會翻轉：")
            for h, would in flips:
                old = "採納" if h["passed"] else "拒絕"
                new = "採納" if would else "拒絕"
                print(f"  {h['date']}  {h['variant']:22s} delta={h['delta']:+.4f} "
                      f"（當時 FLOOR={h.get('floor')}）  {old} → **{new}**")
            print("\n翻轉不會自動套用——改 production 是有後果的動作，"
                  "看過帳本再決定。")
        return

    if args.calibrate:
        calibrate(args.calibrate, args.calibrate_runs, args.folds, args.limit,
                  args.text, args.root, args.calibrate_what)
        return

    if args.calibrate_delta:
        prod = (st.get("production") or {}).get("variant")
        if not prod:
            sys.exit("還沒有 production 可以當基準——先跑一個變體建立基準")
        calibrate_delta(args.calibrate_delta, prod, args.calibrate_runs, args.folds,
                        args.limit, args.text, args.root, args.calibrate_what)
        return

    queue = [q.strip() for q in args.queue.split(",") if q.strip()]
    if args.queue_file and os.path.exists(args.queue_file):
        with open(args.queue_file, encoding="utf-8") as f:
            queue += [
                ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")
            ]
    unknown = [q for q in queue if q not in VARIANTS]
    if unknown:
        sys.exit(f"未知的變體：{unknown}\n可用：{sorted(VARIANTS)}")
    if not queue:
        sys.exit("佇列是空的。用 --queue 或 --queue-file，或看 --status")

    print(f"佇列 {len(queue)} 個：{', '.join(queue)}")
    print(f"GATE_VERSION={xlog.GATE_VERSION}  FLOOR={args.floor}  MIN_WINS={args.min_wins}\n")

    for variant in queue:
        t0 = time.time()
        print(f"── {variant} ──")
        res, log = run_variant(variant, args.folds, args.limit, args.text, args.root)
        minutes = (time.time() - t0) / 60
        if res is None:
            print(f"   失敗（見 {log}）")
            xlog.append(name=variant, stage="end2end", score=None, minutes=minutes,
                        passed=False, note="執行失敗")
            st.setdefault("history", []).append({
                "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "variant": variant, "score": float("nan"), "passed": False,
                "reason": "執行失敗", "minutes": minutes,
            })
            save_state(st)
            continue

        key = data_key(args.folds, args.limit, args.text, args.root)
        passed, delta, wins, reason = gate(
            res, st.get("production"), args.floor, args.min_wins, key=key
        )
        score = res["family_mean_total"]
        print(f"   整族平均 {score:.4f}  {reason}  （{minutes:.1f} 分）")

        xlog.append(
            name=variant, stage="end2end", score=score, delta=delta, minutes=minutes,
            protocol_scores=res["per_protocol"], passed=passed,
            note=f"folds={args.folds} text={args.text} wins={wins}",
        )
        st.setdefault("history", []).append({
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "variant": variant, "score": score, "passed": passed,
            "reason": reason, "minutes": minutes,
            # 判定當時用的門檻與基準——`--recheck` 靠這兩個欄位重判
            "floor": args.floor, "delta": delta, "wins": wins,
            # ⚠️ 判定當時的 production 是誰。沒有這個欄位就看不出
            #    「這個變體是跟誰比的」——佇列順序會讓正交的改動門檻不同，
            #    2026-09-23 的 refine_ens 就是排在 refine_cnnclf 後面而被拒，
            #    對同一個 base 比其實是 +0.0027。
            "vs": (st.get("production") or {}).get("variant"),
        })
        if passed:
            st["production"] = {
                "variant": variant, "score": score,
                "per_protocol": res["per_protocol"],
                "data_key": key,
                "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            }
            print(f"   → 採納為新的 production")
        save_state(st)
        commit(f"chore: record {variant} experiment result", args.no_commit)

    print("\n佇列跑完。`--status` 看目前的 production，"
          "`python -m pvvlm.experiment_log rank` 看增益/小時。")


if __name__ == "__main__":
    main()
