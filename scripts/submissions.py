"""提交紀錄：每份提交檔的出處、CV 分數、以及上傳後的公開 LB 分數。

    .venv-repro/bin/python scripts/submissions.py show
    .venv-repro/bin/python scripts/submissions.py add submissions/x.json --variant pipeline
    .venv-repro/bin/python scripts/submissions.py lb S001 0.6123 --note "第一次上傳"

為什麼要記（RESULTS.md §15.5）
------------------------------
1. **公開 LB 是第一個來自官方評分的數字。** gate 用的是 TIoU 的**重建**值
   （官方評分程式至今未公布），每份提交同時有 CV 與 LB，累積幾筆就能看出
   兩把尺的排序是否一致、偏移多少、重建是否在某處偏離官方。
2. **Private 只看最後一次有效提交**——要知道哪份是何時送的。
3. **可重現**：commit ＋ 變體 ＋ 檔案雜湊，日後能原樣重產。

⚠️ 公開 LB 通常只用部分測試集，雜訊比 CV 大。
   **LB 是校準尺的訊號，不是選模型的依據**——不要用 LB 選門檻或決勝負。

紀錄存在 `docs/submissions.csv`（與實驗帳本一樣只留本機，不進 repo）。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime

LOG = os.path.join("docs", "submissions.csv")
#: 給人看的版本，**由 LOG 自動產生**，不要手改（手改會在下一次登記時被覆寫）。
#: ⚠️ 刻意只留一份事實來源（CSV）：兩份手動維護的紀錄一定會漂移。
DOC = os.path.join("docs", "SUBMISSIONS.md")
#: 變體 → **絕對**的方法描述（完整元件鏈，不依賴「現行 production 是誰」）。
#:
#: ⚠️ 為什麼不直接用變體的 docstring：那些都寫成「現行 production，但……」
#:    這種**相對**描述——production 一換，那句話就失去參照。
#:    提交紀錄要能在兩個月後單獨讀懂，所以這裡寫完整的鏈。
_BASE = ("切分：分模態擬合前景門檻→連通區→CNN 格數計數器→EO 逐列階層式切格｜"
         "精修：3-seed 四角精修集成｜"
         "分類：GBDT（手工特徵）＋crop CNN（含相對亮度通道）各半混合，門檻依 crop 層級 F1｜"
         "根因：L3 模板（依類別與 EO→IR 跨模態規則選語意群的代表句）")
METHOD = {
    "count_rows_tight_L3": _BASE.replace("階層式切格｜", "階層式切格→格子取最小面積旋轉矩形｜")
                                .replace("3-seed 四角精修集成", "3-seed 四角精修集成（在旋轉框 proposal 上訓練）"),
    "count_rows_tightir_L3": _BASE.replace("階層式切格｜", "階層式切格→僅 IR 格子取最小面積旋轉矩形｜")
                                  .replace("3-seed 四角精修集成", "3-seed 四角精修集成（在同樣的 proposal 上訓練）"),
    "count_rows_rel_e2eir_L3": _BASE.replace("門檻依 crop 層級 F1",
                                             "EO 門檻依 crop 層級 F1、IR 門檻依端到端 macro F1"),
    "count_rows_rel_L3": _BASE,
    "count_match_L3": ("切分：分模態擬合前景門檻→連通區→CNN 格數計數器（無逐列階層）｜"
                       "精修：3-seed 四角精修集成｜"
                       "分類：GBDT＋crop CNN（單通道）各半混合，門檻依 crop 層級 F1｜"
                       "根因：L3 模板"),
    "classic_L3": "切分：古典門檻＋均勻切格（無學習元件）｜分類：無（全部 solar_panel）｜根因：L3 模板",
}


def method_of(variant):
    if variant in METHOD:
        return METHOD[variant]
    try:
        from pvvlm.variants import VARIANTS

        doc = (VARIANTS[variant].__doc__ or "").strip().splitlines()
        return f"（相對描述，見變體 docstring）{doc[0].strip()}" if doc else ""
    except Exception:  # noqa: BLE001
        return ""


FIELDS = [
    # 身分與出處
    "id", "created_at", "file", "sha256_8", "file_mb", "variant", "method", "git_commit",
    "git_dirty", "data_fingerprint",
    # CV（gate 的尺）
    "gate_version", "cv_score", "cv_f1_tiou", "cv_fold_std", "cv_crack_f", "cv_hotspot_f",
    "cv_panel_f", "cv_source",
    # 輸出統計
    "n_images", "n_empty_images", "n_objects", "n_eo_objects", "n_ir_objects",
    "n_anomaly", "n_crack", "n_hotspot",
    # 耗時
    "train_min", "infer_min", "total_min", "cache_hit", "cache_key",
    # 檢查與環境
    "format_check", "key_source", "env",
    # 上傳（官方 LB 的拆解：總分、TIoU、文字、各類 TIoU、排名）
    "submitted_at", "public_lb", "lb_tiou", "lb_text", "lb_crack", "lb_hotspot", "lb_panel",
    "lb_rank", "note",
]


SUB_DIR = "submissions"


def id_filename(rid):
    """編號 → 提交檔名，例如 S003 → submissions/s003.json。

    ⚠️ 為什麼用編號當檔名（2026-10-07）：AIdea 拒收了 `2_count_rows_rel_e2eir_L3.json`
       （「上傳檔案不合規則」），同樣內容改名 `s002.json` 就被接受；
       `1_count_rows_tight_L3.json` 也被接受。伺服器有**未公開的檔名規則**
       （長度或字元）。短的編號檔名避開它，方法與分數則記在提交紀錄裡。
    """
    return os.path.join(SUB_DIR, f"{rid.lower()}.json")


class _Lock:
    """紀錄檔的讀–改–寫要上鎖：平行產生的提交可能同時取號，沒鎖會撞號。"""

    def __enter__(self):
        import fcntl

        os.makedirs(os.path.dirname(LOG), exist_ok=True)
        self.f = open(LOG + ".lock", "w")
        fcntl.flock(self.f, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        import fcntl

        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


def _rows():
    if not os.path.exists(LOG):
        return []
    with open(LOG, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _save(rows):
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    render(rows)


def _stats(rows):
    """(已上傳的列, 同時有 CV 與 LB 的列, LB−CV 平均偏移, Spearman 或 None, 最後送出的列, CV 最好的列)

    ⚠️ 「已上傳」只看 LB 是不是數字——沒有 CV 的提交（例如 S004 之後的變體）也要算進去，
       否則「LB 最高」與「最後一次送出」會漏掉它們。
    """
    uploaded = [r for r in rows if _num(r.get("public_lb"))]
    scored = [r for r in uploaded if _num(r.get("cv_score"))]
    last = max(uploaded, key=lambda r: r["submitted_at"]) if uploaded else None
    if not scored:
        return uploaded, scored, None, None, last, None
    cv = [float(r["cv_score"]) for r in scored]
    lb = [float(r["public_lb"]) for r in scored]
    off = sum(b - a for a, b in zip(cv, lb)) / len(cv)
    rho = _spearman(cv, lb) if len(scored) >= 3 else None
    best = max(scored, key=lambda r: float(r["cv_score"]))
    return uploaded, scored, off, rho, last, best


#: 總表用的方法簡述（只寫與其他提交的**差異**；完整方法在各編號的段落）
METHOD_SHORT = {
    "count_rows_tight_L3": "旋轉框（minAreaRect）",
    "count_rows_tightir_L3": "僅 IR 旋轉框",
    "count_rows_rel_e2eir_L3": "軸對齊框＋IR 端到端門檻",
    "count_rows_rel_L3": "軸對齊框",
    "count_match_L3": "無逐列切格、單通道 CNN",
    "classic_L3": "古典切分、無分類器",
}


def render(rows=None):
    """把 CSV 渲染成 `docs/SUBMISSIONS.md`——**以編號為主**：編號、方法、分數。"""
    rows = _rows() if rows is None else rows
    uploaded, scored, off, rho, last, best = _stats(rows)
    g = lambda r, k: r.get(k) or "—"  # noqa: E731
    L = ["# 提交紀錄", "",
         "> ⚠️ 本檔由 `scripts/submissions.py` **自動產生**，不要手改。"
         "事實來源是 `docs/submissions.csv`。", ""]

    L += ["## 總表", "",
          "| 編號 | 檔名 | 上傳時間 | **LB 總分** | 排名 | crack | hotspot | solar_panel | 文字 | CV | 方法 |",
          "|---|---|---|---:|---|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        L.append(f"| **{r['id']}** | `{os.path.basename(r['file'])}` | {g(r, 'submitted_at')} | "
                 f"**{g(r, 'public_lb')}** | {g(r, 'lb_rank')} | {g(r, 'lb_crack')} | "
                 f"{g(r, 'lb_hotspot')} | {g(r, 'lb_panel')} | {g(r, 'lb_text')} | "
                 f"{g(r, 'cv_score')} | {METHOD_SHORT.get(r['variant'], r['variant'])} |")

    L += ["", "## 摘要", ""]
    if uploaded:
        best_lb = max(uploaded, key=lambda r: float(r["public_lb"]))
        L += [f"- 已上傳 **{len(uploaded)}** 份；LB 最高 **{best_lb['public_lb']}**（{best_lb['id']}）"]
    if scored:
        L += [f"- LB − CV 平均偏移 **{off:+.4f}**（CV 是我們重建的尺）"]
        if rho is not None:
            L.append(f"- CV 與 LB 的排序相關 **{rho:+.3f}**（+1 ＝ 兩把尺排序一致）")
    if last:
        L.append(f"- 最後一次送出：**{last['id']}**——⚠️ Private 看的是**最後一次有效提交**")
        if best and last["id"] != best["id"]:
            L.append(f"  - 提醒：CV 最好的是 {best['id']}，不是最後送的那份")
    if not uploaded:
        L.append(f"- 已登記 {len(rows)} 份，還沒有 LB 分數")

    L += ["", "## 各編號", ""]
    for r in rows:
        L += [f"### {r['id']} — `{os.path.basename(r['file'])}`", "",
              f"變體 `{r['variant']}`，產生於 {r['created_at']}", "", "**方法**", ""]
        for part in (r.get("method") or "（未記錄）").split("｜"):
            L.append(f"- {part}")
        L += ["", "**分數**", "",
              f"- 公開 LB：**{g(r, 'public_lb')}**（排名 {g(r, 'lb_rank')}、上傳 {g(r, 'submitted_at')}）"
              f"｜F1_TIoU {g(r, 'lb_tiou')}、F1_TEXT {g(r, 'lb_text')}"
              f"｜crack {g(r, 'lb_crack')}、hotspot {g(r, 'lb_hotspot')}、solar_panel {g(r, 'lb_panel')}",
              f"- CV（`{g(r, 'gate_version')}`）：整族 {g(r, 'cv_score')}、F1_TIoU {g(r, 'cv_f1_tiou')}"
              f"｜crack {g(r, 'cv_crack_f')}、hotspot {g(r, 'cv_hotspot_f')}、solar_panel {g(r, 'cv_panel_f')}"
              f"（{g(r, 'cv_source')}）",
              "", "**輸出與出處**", "",
              f"- {g(r, 'n_images')} 張影像、{g(r, 'n_objects')} 個物件（EO {g(r, 'n_eo_objects')}"
              f"／IR {g(r, 'n_ir_objects')}）、異常 {g(r, 'n_anomaly')}"
              f"（crack {g(r, 'n_crack')}／hotspot {g(r, 'n_hotspot')}）、{g(r, 'file_mb')} MB",
              f"- commit `{g(r, 'git_commit')}`（工作區 {g(r, 'git_dirty')}）、"
              f"資料指紋 `{g(r, 'data_fingerprint')}`、檔案 sha256 `{g(r, 'sha256_8')}`",
              f"- 耗時：訓練 {g(r, 'train_min')} 分、推論 {g(r, 'infer_min')} 分、總計 {g(r, 'total_min')} 分",
              f"- 環境：{g(r, 'env')}｜官方格式檢查 {g(r, 'format_check')}｜key 來源 {g(r, 'key_source')}"]
        if r.get("note"):
            L += ["", f"**備註**：{r['note']}"]
        L.append("")
    os.makedirs(os.path.dirname(DOC), exist_ok=True)
    with open(DOC, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


def data_fingerprint():
    """`repro/data_manifest.json` 的整體指紋——證明用的是同一份資料。"""
    try:
        with open(os.path.join("repro", "data_manifest.json"), encoding="utf-8") as f:
            return json.load(f)["all_sha256"][:16]
    except (OSError, ValueError, KeyError):
        return ""


def git_dirty():
    """工作區裡 `src/`、`scripts/` 有沒有未提交的修改。

    ⚠️ 有的話，記下的 commit **不能完整描述**實際跑的程式碼——
       論文要能重現，就必須在乾淨的工作區上產生提交檔。
    """
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts"],
                             capture_output=True, text=True, check=True).stdout
        return "dirty" if out.strip() else "clean"
    except (OSError, subprocess.CalledProcessError):
        return ""


def git_head():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _current_gate():
    try:
        from pvvlm import experiment_log as xlog

        return xlog.GATE_VERSION
    except Exception:  # noqa: BLE001
        return ""


def cv_info(variant, gate=None):
    """這個變體在 gate 上的 CV 結果。

    ⚠️ **只接受 gate 的正式評測**：`clf_seed == 0` 且屬於現行的尺。
       `cache/eval_<variant>.json` 曾被換 seed 的校準覆寫（RESULTS.md §14.35），
       2026-10-07 實查 `count_rows_rel_e2eir_L3` 的檔案仍是 **seed 3**（0.7205，
       正式值是 0.7204）。直接讀的話，提交紀錄會**靜靜地填成另一個 seed 的結果**。
       → 檔案不合格就退回 gate 歷史裡的正式分數，逐類欄位留空並註明，不硬填。
    """
    # `gate` 給定時用那把尺驗證（例如登記「當時用舊尺選出來的」提交），否則用現行的尺
    gate = gate or _current_gate()
    out = {"gate_version": gate, "cv_score": "", "cv_f1_tiou": "", "cv_fold_std": "",
           "cv_crack_f": "", "cv_hotspot_f": "", "cv_panel_f": "", "cv_source": ""}
    p = os.path.join("cache", f"eval_{variant}.json")
    try:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        d = None
    if d and d.get("clf_seed") == 0 and d.get("gate_version") == gate:
        stds = list((d.get("per_protocol_std") or {}).values())
        pc = d.get("per_class_protocol_a") or {}
        out.update(
            cv_score=f"{d['family_mean_total']:.4f}",
            cv_f1_tiou=f"{d['family_mean_tiou']:.4f}",
            cv_fold_std=f"{sum(stds) / len(stds):.4f}" if stds else "",
            cv_crack_f=f"{pc['crack']['F']:.4f}" if "crack" in pc else "",
            cv_hotspot_f=f"{pc['hotspot']['F']:.4f}" if "hotspot" in pc else "",
            cv_panel_f=f"{pc['solar_panel']['F']:.4f}" if "solar_panel" in pc else "",
            cv_source="gate 正式評測（clf_seed 0）",
        )
        return out
    # 退回 gate 歷史：只有整族分數，沒有逐類
    try:
        with open(os.path.join("cache", "loop_state.json"), encoding="utf-8") as f:
            hist = json.load(f).get("history", [])
        hit = [h for h in hist if h.get("variant") == variant and h.get("score") is not None
               and (h.get("gate_version") in (None, gate))]
        if hit:
            out.update(cv_score=f"{hit[-1]['score']:.4f}",
                       cv_source="gate 歷史分數（評測檔非正式 seed，逐類不可得）")
            return out
    except (OSError, ValueError):
        pass
    out["cv_source"] = "無 CV 紀錄"
    return out


def cv_of(variant):
    """相容舊呼叫：(整族分數, 尺)。"""
    i = cv_info(variant)
    return i["cv_score"], i["gate_version"]


def env_info():
    import platform

    try:
        import torch

        tv = torch.__version__
    except ImportError:
        tv = "none"
    try:
        from pvvlm import repro

        th = repro.THREADS
    except Exception:  # noqa: BLE001
        th = "?"
    return f"python {platform.python_version()}｜torch {tv}｜執行緒 {th}｜{platform.machine()}"


def output_stats(sub, raw_bytes):
    """提交檔本身的統計——兩份 LB 差很多時，第一個要看的就是輸出是否異常。"""
    labs = [(k, o.get("label")) for k, v in sub.items() for o in v]
    return {
        "file_mb": f"{raw_bytes / 1e6:.2f}",
        "n_images": len(sub),
        "n_empty_images": sum(1 for v in sub.values() if not v),
        "n_objects": len(labs),
        "n_eo_objects": sum(1 for k, _ in labs if "/EO/" in k),
        "n_ir_objects": sum(1 for k, _ in labs if "/IR/" in k),
        "n_anomaly": sum(1 for _, l in labs if l in ("hotspot", "crack")),
        "n_crack": sum(1 for _, l in labs if l == "crack"),
        "n_hotspot": sum(1 for _, l in labs if l == "hotspot"),
    }


def record(path, variant, commit=None, note="", created_at=None, cv_gate=None, rename=True,
           **extra):
    """登記一份提交檔，回傳它的 id。同一個檔案內容不重複登記。

    `extra` 可帶：train_min / infer_min / total_min / cache_hit / cache_key /
    format_check / key_source。未知的鍵會被忽略（只收 FIELDS 裡有的）。
    """
    with open(path, "rb") as f:
        raw = f.read()
    sha = hashlib.sha256(raw).hexdigest()[:8]
    with _Lock():
        rows = _rows()
        for r in rows:
            if r["sha256_8"] == sha:
                return r["id"]
        sub = json.loads(raw)
        rid = f"S{len(rows) + 1:03d}"
        if rename:
            dst = id_filename(rid)
            if os.path.abspath(dst) != os.path.abspath(path):
                os.makedirs(SUB_DIR, exist_ok=True)
                os.replace(path, dst)
            path = dst
        return _append(rows, rid, path, sha, sub, raw, variant, commit, note, created_at,
                       cv_gate, extra)


def _append(rows, rid, path, sha, sub, raw, variant, commit, note, created_at, cv_gate, extra):
    row = {k: "" for k in FIELDS}
    row.update({
        "id": rid, "created_at": created_at or datetime.now().strftime("%Y-%m-%d %H:%M"),
        "file": path, "sha256_8": sha, "variant": variant, "method": method_of(variant),
        "git_commit": commit or git_head(), "env": env_info(), "note": note,
        "data_fingerprint": data_fingerprint(),
    })
    row.update(cv_info(variant, cv_gate))
    row.update(output_stats(sub, len(raw)))
    for k, v in extra.items():
        if k in FIELDS and v is not None:
            row[k] = f"{v:.1f}" if isinstance(v, float) else v
    rows.append(row)
    _save(rows)
    return rid


def set_lb(rid, score, note="", when=None, **parts):
    """登記 LB 分數。`parts` 可帶官方拆解：tiou / text / crack / hotspot / panel / rank。

    ⚠️ 拆解比總分有用得多：各類別的官方 TIoU 是校準我們重建那把尺最直接的資料。
    """
    with _Lock():
        return _set_lb(rid, score, note, when, parts)


def _set_lb(rid, score, note, when, parts):
    rows = _rows()
    for r in rows:
        if r["id"] == rid:
            for k, v in parts.items():
                if v is not None:
                    r[f"lb_{k}"] = v if k == "rank" else f"{float(v):.5f}"
            r["public_lb"] = f"{float(score):.7f}"
            r["submitted_at"] = when or datetime.now().strftime("%Y-%m-%d %H:%M")
            if note:
                r["note"] = (r["note"] + "；" if r["note"] else "") + note
            _save(rows)
            return r
    sys.exit(f"找不到 {rid}")


def _num(x):
    """可轉成數字才算有分數（「作廢」、空字串都不算）。"""
    try:
        float(x)
        return True
    except (TypeError, ValueError):
        return False


def void(rid, reason):
    """把一筆提交標記為作廢（例如輸出有缺），**不要上傳**。紀錄保留，供追溯。"""
    with _Lock():
        rows = _rows()
        for r in rows:
            if r["id"] == rid:
                r["public_lb"] = "作廢"
                r["note"] = f"⛔ 作廢：{reason}" + ("；" + r["note"] if r["note"] else "")
                _save(rows)
                return r
        sys.exit(f"找不到 {rid}")


def unvoid(rid, reason):
    """撤銷作廢（例如當初的作廢理由只是推測，決定實際上傳驗證）：清掉「作廢」，備註保留原因與撤銷理由。"""
    with _Lock():
        rows = _rows()
        for r in rows:
            if r["id"] == rid:
                if r["public_lb"] != "作廢":
                    sys.exit(f"{rid} 不是作廢狀態")
                r["public_lb"] = ""
                r["note"] = f"↩︎ 撤銷作廢：{reason}；" + r["note"].replace("⛔ 作廢：", "（原作廢理由）", 1)
                _save(rows)
                return r
        sys.exit(f"找不到 {rid}")


def _spearman(a, b):
    def rank(x):
        o = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        for k, i in enumerate(o):
            r[i] = float(k)
        return r
    ra, rb = rank(a), rank(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return cov / (va * vb) if va and vb else float("nan")


def show():
    rows = _rows()
    if not rows:
        print("還沒有任何提交紀錄")
        return
    print(f"{'id':5s} {'建立':16s} {'變體':26s} {'CV':>7s} {'LB':>7s} {'送出':16s} "
          f"{'異常':>5s} {'commit':8s} 檔案")
    for r in rows:
        print(f"{r['id']:5s} {r['created_at']:16s} {r['variant']:26s} {r['cv_score']:>7s} "
              f"{r['public_lb'] or '—':>7s} {r['submitted_at'] or '未送':16s} "
              f"{r['n_anomaly']:>5s} {r['git_commit']:8s} {os.path.basename(r['file'])}")
        if r.get("method"):
            for part in r["method"].split("｜"):
                print(f"      {part}")
    scored = [r for r in rows if _num(r["public_lb"]) and _num(r["cv_score"])]
    if scored:
        cv = [float(r["cv_score"]) for r in scored]
        lb = [float(r["public_lb"]) for r in scored]
        off = sum(b - a for a, b in zip(cv, lb)) / len(cv)
        print(f"\n已有 LB 的 {len(scored)} 份：LB − CV 平均偏移 {off:+.4f}")
        if len(scored) >= 3:
            print(f"CV 與 LB 的排序相關（Spearman）= {_spearman(cv, lb):+.3f}"
                  "（+1 = 我們的尺與官方排序一致）")
        last = max(scored, key=lambda r: r["submitted_at"])
        best_cv = max(scored, key=lambda r: float(r["cv_score"]))
        print(f"\n最後一次送出：{last['id']}（{last['variant']}）"
              "——⚠️ Private 看的是**最後一次有效提交**")
        if last["id"] != best_cv["id"]:
            print(f"   提醒：CV 最好的是 {best_cv['id']}（{best_cv['variant']}），不是最後送的那份")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("add")
    a.add_argument("file")
    a.add_argument("--variant", required=True)
    a.add_argument("--commit", default=None, help="產生時的 commit（預設取目前 HEAD）")
    a.add_argument("--note", default="")
    b = sp.add_parser("lb", help="登記公開 LB 分數（上傳後由你提供）")
    b.add_argument("id")
    b.add_argument("score", type=float)
    b.add_argument("--note", default="")
    b.add_argument("--when", default=None, help="送出時間，預設現在")
    for k in ("tiou", "text", "crack", "hotspot", "panel"):
        b.add_argument(f"--{k}", type=float, default=None, help=f"官方拆解：{k}")
    b.add_argument("--rank", default=None, help="排名，例如 54/56")
    v = sp.add_parser("void", help="標記為作廢（不要上傳）")
    v.add_argument("id")
    v.add_argument("reason")
    u = sp.add_parser("unvoid", help="撤銷作廢（要上傳驗證）")
    u.add_argument("id")
    u.add_argument("reason")
    sp.add_parser("show")
    sp.add_parser("render", help="重新產生 docs/SUBMISSIONS.md")
    args = ap.parse_args()
    if args.cmd == "add":
        print(record(args.file, args.variant, args.commit, args.note))
    elif args.cmd == "lb":
        r = set_lb(args.id, args.score, args.note, args.when, tiou=args.tiou, text=args.text,
                   crack=args.crack, hotspot=args.hotspot, panel=args.panel, rank=args.rank)
        print(f"{r['id']} {r['variant']}：CV {r['cv_score']} → LB {r['public_lb']}")
    elif args.cmd == "void":
        r = void(args.id, args.reason)
        print(f"{r['id']} 已標記作廢：{args.reason}")
    elif args.cmd == "unvoid":
        r = unvoid(args.id, args.reason)
        print(f"{r['id']} 已撤銷作廢：{args.reason}")
    elif args.cmd == "render":
        render()
        print(f"已產生 {DOC}")
    else:
        show()


if __name__ == "__main__":
    main()
