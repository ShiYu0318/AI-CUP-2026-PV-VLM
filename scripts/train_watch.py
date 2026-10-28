"""YOLO 訓練的進度條與訓練曲線（隨時可跑，不影響訓練本身）。

    .venv-yolo/bin/python scripts/train_watch.py                    # 最近一次訓練
    .venv-yolo/bin/python scripts/train_watch.py all_3cls_s1024     # 指定 cache/yolo_runs/<名稱>
    .venv-yolo/bin/python scripts/train_watch.py --watch 60         # 每 60 秒刷新一次
    open cache/yolo_runs/<名稱>/curves.png                           # 看曲線圖

- 進度：整體 epoch、目前 epoch 的 batch、每步秒數、預計完成時間——從訓練 log 讀
  （`cache/logs/` 底下內容含 `name=<名稱>,` 的 .log；也可用 --log 指定）
- 曲線：每個 epoch 的 `results.csv` → `curves.png`（訓練／驗證損失、mAP、學習率）
  `scripts/yolo_train.py` 每個 epoch 結束時也會自動呼叫 `plot()` 更新這張圖

⚠️ 用全部資料訓練的模型（例如 all_3cls），驗證集也在訓練集裡，mAP 只代表擬合程度、不代表泛化。
"""
import argparse
import csv
import glob
import os
import re
import sys
import time

RUNS = os.path.join("cache", "yolo_runs")
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_PROG = re.compile(r"^\s*(\d+)/(\d+)\s.*?(\d+)%.*?\s(\d+)/(\d+)\s+([\d.]+)(s/it|it/s)\s+([\d:]+)<([\d:]+)")


def read_results(run_dir):
    p = os.path.join(run_dir, "results.csv")
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return [{k.strip(): float(v) for k, v in r.items() if v.strip()} for r in csv.DictReader(f)]


def read_args(run_dir):
    out = {}
    p = os.path.join(run_dir, "args.yaml")
    if os.path.exists(p):
        for line in open(p):
            k, _, v = line.partition(":")
            out[k.strip()] = v.strip()
    return out


def find_log(name):
    """cache/logs/（及舊位置 cache/）底下內容含 `name=<名稱>,` 的最新 .log。"""
    hits = []
    for p in glob.glob(os.path.join("cache", "logs", "*.log")) + glob.glob(os.path.join("cache", "*.log")):
        with open(p, "rb") as f:
            if f"name={name},".encode() in f.read(200_000):
                hits.append(p)
    return max(hits, key=os.path.getmtime) if hits else None


def last_progress(log):
    """log 中最後一行 batch 進度：(epoch, epochs, batch, batches, 每步秒數, 已用, 剩餘)。"""
    with open(log, "rb") as f:
        f.seek(max(0, os.path.getsize(log) - 400_000))
        text = f.read().decode("utf-8", "replace")
    for line in reversed(re.split(r"[\r\n]", text)):
        m = _PROG.match(_ANSI.sub("", line))
        if m:
            e, E, _, b, B, rate, unit, used, left = m.groups()
            spi = float(rate) if unit == "s/it" else 1 / max(float(rate), 1e-9)
            return int(e), int(E), int(b), int(B), spi, used, left
    return None


def bar(frac, width=30):
    n = int(round(frac * width))
    return "█" * n + "░" * (width - n)


def hms(sec):
    sec = int(sec)
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def plot(run_dir):
    """results.csv → run_dir/curves.png；回傳圖檔路徑（還沒有任何 epoch 時回傳 None）。"""
    rows = read_results(run_dir)
    if not rows:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [r["epoch"] for r in rows]
    panels = [
        ("訓練損失", [k for k in ("train/box_loss", "train/seg_loss", "train/cls_loss") if k in rows[0]]),
        ("驗證損失", [k for k in ("val/box_loss", "val/seg_loss", "val/cls_loss") if k in rows[0]]),
        ("驗證 mAP", [k for k in ("metrics/mAP50(M)", "metrics/mAP50-95(M)", "metrics/mAP50-95(B)") if k in rows[0]]),
        ("學習率", [k for k in ("lr/pg0",) if k in rows[0]]),
    ]
    for fam in ("PingFang TC", "Heiti TC", "Arial Unicode MS"):
        from matplotlib import font_manager

        if any(f.name == fam for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = fam
            break
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, (title, keys) in zip(axes.flat, panels):
        for k in keys:
            ax.plot(ep, [r.get(k, float("nan")) for r in rows], marker="o", ms=3, label=k.split("/", 1)[1])
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.grid(alpha=.3)
        if keys:
            ax.legend(fontsize=8)
    a = read_args(run_dir)
    fig.suptitle(f"{os.path.basename(run_dir)}｜{os.path.basename(a.get('model', ''))}｜imgsz {a.get('imgsz', '?')}"
                 f"｜{len(rows)}/{a.get('epochs', '?')} epoch")
    fig.tight_layout()
    out = os.path.join(run_dir, "curves.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def report(name, log=None):
    run_dir = os.path.join(RUNS, name)
    a, rows = read_args(run_dir), read_results(run_dir)
    E = int(a.get("epochs", 0) or 0)
    print(f"\n{name}｜{a.get('model', '?')}｜imgsz {a.get('imgsz', '?')}｜batch {a.get('batch', '?')}"
          f"｜資料 {a.get('data', '?')}")
    log = log or find_log(name)
    p = last_progress(log) if log else None
    done = len(rows)
    if E and done >= E:
        times = [r["time"] for r in rows if "time" in r]
        print(f"  已完成   {bar(1)} 100.0%  {done}/{E} epoch" + (f"｜共 {hms(times[-1])}" if times else ""))
    elif p:
        e, E, b, B, spi, used, left = p
        frac = ((e - 1) + b / B) / E
        print(f"  整體     {bar(frac)} {frac:6.1%}  epoch {e}/{E}")
        print(f"  本 epoch {bar(b / B)} {b / B:6.1%}  batch {b}/{B}｜{spi:.2f} s/步｜已用 {used}、剩 {left}")
        # 每個 epoch 的實際耗時（含驗證）取 results.csv 相鄰累計秒數差的中位數；
        # --resume 後累計秒數會歸零（差為負），排除。沒有可用的差時用每步秒數估
        times = [r["time"] for r in rows if "time" in r]
        diffs = sorted(b - a for a, b in zip(times, times[1:]) if b > a)
        per_epoch = diffs[len(diffs) // 2] if diffs else spi * B
        remain = (B - b) * spi + (E - e) * per_epoch
        print(f"  每 epoch 約 {hms(per_epoch)}｜預計還要 {hms(remain)}"
              f"（{time.strftime('%m/%d %H:%M', time.localtime(time.time() + remain))} 完成）")
        if log and time.time() - os.path.getmtime(log) > 600:
            print(f"  ⚠️ log 已 {int((time.time() - os.path.getmtime(log)) / 60)} 分鐘沒有更新——訓練可能已結束或中斷")
    else:
        print(f"  已完成 {done}/{E} epoch（找不到進度 log{'' if log else '；可用 --log 指定'}）")
    if rows:
        r = rows[-1]
        keys = [("train/box_loss", "box"), ("train/seg_loss", "seg"), ("train/cls_loss", "cls"),
                ("metrics/mAP50(M)", "mAP50(M)"), ("metrics/mAP50-95(M)", "mAP50-95(M)")]
        print(f"  epoch {int(r['epoch'])}：" + "、".join(f"{lab} {r[k]:.4f}" for k, lab in keys if k in r))
    out = plot(run_dir)
    if out:
        print(f"  曲線圖：{out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?", help="cache/yolo_runs/ 底下的名稱；省略 = 最近更新的那次")
    ap.add_argument("--log", default=None)
    ap.add_argument("--watch", type=int, default=0, help="每 N 秒刷新一次（Ctrl-C 結束）")
    a = ap.parse_args()
    name = a.name
    if not name:
        dirs = [d for d in glob.glob(os.path.join(RUNS, "*")) if os.path.isdir(d)]
        if not dirs:
            sys.exit(f"{RUNS} 底下沒有任何訓練")
        name = os.path.basename(max(dirs, key=lambda d: max(os.path.getmtime(p) for p in
                                                             glob.glob(os.path.join(d, "**"), recursive=True))))
    while True:
        if a.watch:
            print("\033[2J\033[H", end="")
        report(name, a.log)
        if not a.watch:
            break
        time.sleep(a.watch)


if __name__ == "__main__":
    main()
