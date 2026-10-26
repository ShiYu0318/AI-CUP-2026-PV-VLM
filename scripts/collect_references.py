"""把多個競賽 repo 的文件裡出現過的論文／GitHub 連結整理成一份清單。

    .venv-repro/bin/python scripts/collect_references.py \
        --roots ../AI-CUP-2026-GO:圍棋 . :PV \
        --out ../AI-CUP-2026-參考連結清單.md

做三件事
--------
1. 掃 `<root>/docs/*.md` 與 `<root>/README.md`，抽出所有 URL 與 markdown 連結文字
2. 對每個 arXiv id 抓 abs 頁，取 `citation_title`，**並掃摘要裡的 github.com 連結**
3. 對非 arXiv 的論文頁做同樣的 github 掃描

⚠️ **只收錄文件裡真實出現過的連結**，不補充、不推測。
   這份清單不是文獻回顧，是**既有引用的索引**——
   用途是回答「這個方向之前查過什麼」。

⚠️ 第 2 步是這支的價值所在：論文自己釋出的 repo 通常比文件裡引用的
   第三方實作更接近論文描述的方法，而那些連結原本不在任何文件裡。

⚠️ 抓網頁會被快取到 `--cache`，重跑不會重抓。改文件之後重跑只會付第 1 步的成本。
"""
from __future__ import annotations

import argparse
import collections
import glob
import html
import json
import os
import re
import subprocess

URL_RE = re.compile(r'https?://[^\s)>"`\]]+')
MD_RE = re.compile(r'\[([^\]]+)\]\((https?://[^)\s]+)\)')
ARXIV_RE = re.compile(r'arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5})')
GH_RE = re.compile(r'https?://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+')

#: 範本佔位、自己的 repo、套件索引——不是參考資料
JUNK = {
    "https://github.com/",
    "https://download.pytorch.org/whl/cu124",
}
#: 以這些開頭的一律丟掉。⚠️ 用前綴而不是完整字串：
#: URL 的擷取正規式會在 `>` 斷開，所以 `.../code/<owner>/<slug>` 實際抽到的是
#: `.../code/<owner`——用完整字串比對會漏掉。
JUNK_PREFIX = ("https://www.kaggle.com/code/<",)

#: markdown 連結文字是這些泛稱時，改用從 URL 推導的名稱
GENERIC = {
    "code", "discussion", "github", "kaggle", "releases", "程式碼", "論文", "連結",
    "paper", "repo", "pdf", "aidea", "arxiv", "程式", "dataset", "資料集", "title",
    "writeup", "writeups", "blog", "gt", "29",
}


def scan_docs(roots):
    """{url: {"titles": set, "scopes": set}}"""
    info = collections.defaultdict(lambda: {"titles": set(), "scopes": set()})
    for root, scope in roots:
        files = sorted(glob.glob(os.path.join(root, "docs", "*.md")))
        readme = os.path.join(root, "README.md")
        if os.path.exists(readme):
            files.append(readme)
        for f in files:
            txt = open(f, encoding="utf-8").read()
            for t, u in MD_RE.findall(txt):
                u = u.rstrip(".,;:")
                info[u]["titles"].add(re.sub(r"\s+", " ", t).strip())
                info[u]["scopes"].add(scope)
            for u in URL_RE.findall(txt):
                info[u.rstrip(".,;:")]["scopes"].add(scope)
    return {u: v for u, v in info.items()
            if u not in JUNK and not u.startswith(JUNK_PREFIX)}


def fetch(url, cache):
    key = os.path.join(cache, re.sub(r"[^A-Za-z0-9]", "_", url)[:120] + ".html")
    if os.path.exists(key):
        return open(key, encoding="utf-8", errors="replace").read()
    try:
        out = subprocess.run(["curl", "-sL", "--max-time", "25", url],
                             capture_output=True, timeout=40).stdout
        txt = out.decode("utf-8", "replace")
    except Exception:
        txt = ""
    os.makedirs(cache, exist_ok=True)
    open(key, "w", encoding="utf-8").write(txt)
    return txt


def enrich(urls, cache):
    """回傳 {url: {"title": str|None, "repos": [str]}}。"""
    out = {}
    for u in sorted(urls):
        m = ARXIV_RE.search(u)
        is_paper = bool(m) or any(
            k in u for k in ("openaccess", "springer", "sciencedirect", "ecva.net",
                             "pmc.ncbi", "doi.org", "researchgate")
        )
        if not is_paper:
            continue
        page = fetch(f"https://arxiv.org/abs/{m.group(1)}" if m else u, cache)
        title = None
        tm = re.search(r'<meta name="citation_title" content="([^"]*)"', page)
        if tm:
            title = html.unescape(tm.group(1))
        repos = sorted({g.rstrip(".") for g in GH_RE.findall(page)})
        out[u] = {"title": title, "repos": repos}
    return out


def url_label(u):
    m = re.search(r"github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)", u)
    if m:
        s = f"{m.group(1)}/{m.group(2)}"
        if "/releases/tag/" in u or "/blob/" in u or "/releases/download/" in u:
            s += " · " + u.rsplit("/", 1)[-1]
        elif u.rstrip("/").endswith("/releases"):
            s += " · releases"
        return s
    m = re.search(r"kaggle\.com/(?:competitions|datasets|code)/([^/]+)"
                  r"(?:/(discussion|writeups)/?([0-9A-Za-z-]*))?", u)
    if m:
        return m.group(1) + (f" · {m.group(2)} {m.group(3)}" if m.group(2) else "")
    m = ARXIV_RE.search(u)
    if m:
        return "arXiv:" + m.group(1)
    m = re.search(r"aidea-web\.tw/topic/([0-9a-f]{8})", u)
    if m:
        return "AIdea topic " + m.group(1)
    return u.split("//", 1)[-1].split("?")[0].rstrip("/")


def is_alive(status):
    """⚠️ 3xx 是重導、403 是反爬蟲擋 curl——兩者都不是「連結壞了」。
    只有 4xx（403 除外）與 5xx、以及連不上（000）才算失效。"""
    return status is None or status.startswith("2") or status.startswith("3") or status == "403"


def alive(url, cache):
    """回傳 HTTP 狀態碼字串；結果快取，重跑不重打。"""
    key = os.path.join(cache, "status_" + re.sub(r"[^A-Za-z0-9]", "_", url)[:110] + ".txt")
    if os.path.exists(key):
        return open(key).read().strip()
    try:
        out = subprocess.run(
            ["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", "--max-time", "15", url],
            capture_output=True, timeout=25).stdout.decode().strip()
    except Exception:
        out = "000"
    os.makedirs(cache, exist_ok=True)
    open(key, "w").write(out)
    return out


def kind(u):
    if "github.com" in u:
        return "github"
    if "arxiv.org" in u:
        return "arxiv"
    if "kaggle.com" in u:
        return "kaggle"
    if any(k in u for k in ("aidea-web", "aicup.tw", "go.aicup", "tbrain")):
        return "comp"
    if any(k in u for k in ("openaccess", "springer", "sciencedirect", "nature.com",
                            "ieee", "doi.org", "pmc.ncbi", "pubmed", "mlr.press",
                            "researchgate", "ecva.net", "chessmetrics")):
        return "paper"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True,
                    help="每個是 <路徑>:<標記>，例如 ../AI-CUP-2026-GO:圍棋")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="cache/refpages")
    ap.add_argument("--verify", action="store_true",
                    help="檢查每個連結是否還活著，死連結會被標出來。"
                         "⚠️ 死連結不會被移除——它仍然是『文件裡引用過的東西』，"
                         "抹掉會讓人以為從來沒引用過")
    args = ap.parse_args()

    roots = [tuple(r.rsplit(":", 1)) for r in args.roots]
    info = scan_docs(roots)
    meta = enrich(info, args.cache)

    items = []
    for u, v in info.items():
        m = meta.get(u, {})
        cands = [t for t in v["titles"]
                 if t.strip().lower().strip("（）()[]") not in GENERIC
                 and len(t.strip()) > 3 and not t.startswith("http")]
        items.append({
            "url": u,
            "label": m.get("title") or (max(cands, key=len) if cands else url_label(u)),
            "scopes": sorted(v["scopes"]),
            "repos": m.get("repos", []),
            "kind": kind(u),
            "status": None,
        })
    items.sort(key=lambda x: x["label"].lower())

    dead = []
    if args.verify:
        for x in items:
            x["status"] = alive(x["url"], args.cache)
            for g in x["repos"]:
                st = alive(g, args.cache)
                if not is_alive(st):
                    dead.append((g, st, x["label"]))
            if not is_alive(x["status"]):
                dead.append((x["url"], x["status"], x["label"]))

    n_repo = len({g for x in items for g in x["repos"]})
    scopes = sorted({s for x in items for s in x["scopes"]})
    L = [f"# 競賽文件裡的論文與 GitHub 連結清單", "",
         "> 由 `scripts/collect_references.py` 自動產生。",
         "> **只收錄文件裡真實出現過的連結**，沒有補充、沒有推測。",
         "> 標 `↳ 論文附的程式` 的是**掃論文頁面才挖出來的**，原本不在任何文件裡。", "",
         f"**{len(items)} 個連結** ＋ **{n_repo} 個從論文裡挖出來的 repo**", ""]
    if args.verify:
        L += [f"連結存活檢查：**{len(items) + n_repo - len(dead)} / {len(items) + n_repo} 可連**", ""]
        if dead:
            L += ["⚠️ **以下連結已失效**（仍保留在清單裡——"
                  "它們是文件裡引用過的東西，抹掉會讓人以為從來沒引用過）：", ""]
            for u, st, lab in sorted(set(dead)):
                L.append(f"- `{st}` [{lab}]({u})")
            L.append("")

    def block(title, sel):
        rows = [x for x in items if sel(x)]
        if not rows:
            return
        L.append(f"## {title}（{len(rows)}）")
        L.append("")
        for x in rows:
            tag = " `[" + "＋".join(x["scopes"]) + "]`" if len(scopes) > 1 else ""
            mark = "" if x["status"] is None or is_alive(x["status"]) else " ⚠️失效"
            L.append(f"- [{x['label']}]({x['url']}){tag}{mark}")
            for g in x["repos"]:
                L.append(f"  - ↳ 論文附的程式：<{g}>")
        L.append("")

    # `--roots` 的順序就是章節順序——把競賽官方排在每一段最前面
    order = [s for _, s in roots if s in scopes] + [s for s in scopes
                                                    if s not in [t for _, t in roots]]
    for sc in order:
        for k, name in (("comp", "競賽官方"), ("arxiv", "論文（arXiv）"),
                        ("paper", "論文（非 arXiv）"), ("github", "GitHub"),
                        ("kaggle", "Kaggle"), ("other", "其他")):
            block(f"{sc}｜{name}", lambda x, k=k, sc=sc: x["kind"] == k and x["scopes"] == [sc])
    block("兩案共用", lambda x: len(x["scopes"]) > 1)

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"已寫出 {args.out}：{len(items)} 個連結、{n_repo} 個論文附帶 repo")


if __name__ == "__main__":
    main()
