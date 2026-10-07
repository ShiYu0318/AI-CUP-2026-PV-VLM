"""合成中心句 vs 群內 medoid：文字分 L4 之上還有沒有空間。

    .venv/bin/python scripts/synth_reason.py --folds 4

背景（docs/01 §4.3）
--------------------
`medoid` 是「從訓練折的模板池裡挑一句」的上界，實測 L4 = **0.8025**。
但 BERTScore 量的是**語意相似度**，答案不需要出現在訓練集裡——
一句刻意寫成「群內平均」的合成句，可能比群裡任何一句都高。

這支用 beam search 把群內模板的子句拼起來，目標函數就是
「對群內分布的期望 BERTScore」。

⚠️ 搜尋的目標函數必須與評分函數是**同一個**。用 bigram 代理指標搜出來的句子
   是在優化 bigram，不是優化分數。所以這支一律吃真 BertScorer。

⚠️ 模板池只在**訓練折**上建、在驗證折上作答，跟 `text_ladder.py` 同一個協定。
"""
from __future__ import annotations

# ⚠️ **必須早於 numpy / torch / cv2 的 import**：固定執行緒數，
#    否則同一份輸入在不同機器負載下會給出不同的數字（RESULTS.md §14.26）。
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse
import collections
import json
import statistics

from pvvlm.dataset import kfold_splits, list_indices, load_split
from pvvlm.reasons import CLASSIFY, build_bank, synth_centroid
from pvvlm.text_score import BertScorer


def medoid_from(counter, scorer):
    keys = list(counter)
    if not keys:
        return None, 0.0
    w = [counter[k] for k in keys]
    tot = sum(w)
    M = scorer.pairwise(keys).tolist()
    best, bs = None, -1.0
    for i, h in enumerate(keys):
        s = sum(wi * M[i][j] for j, wi in enumerate(w)) / tot
        if s > bs:
            best, bs = h, s
    return best, bs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/train_set")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--beam", type=int, default=8)
    ap.add_argument("--out", default="cache/synth_reason.json")
    args = ap.parse_args()

    idx = list_indices(args.root)
    S = load_split(args.root, idx)
    has_crack = {i: any(s.label == "crack" for s in S[(i, "EO")].shapes) for i in idx}
    inst = [
        (i, sh.label, sh.reason, has_crack[i])
        for (i, m), s in S.items()
        for sh in s.shapes
        if sh.label in CLASSIFY and sh.reason
    ]

    scorer = BertScorer()
    rows = collections.OrderedDict()
    chosen = {}

    def note(name, v):
        rows.setdefault(name, []).append(v)

    for fold, (tr, va) in enumerate(kfold_splits(idx, k=args.folds)):
        bank = build_bank(args.root, indices=set(tr))
        med, syn = {}, {}
        for label, groups in bank.items():
            for g, c in groups.items():
                med[(label, g)] = medoid_from(c, scorer)[0]
                s, sc = synth_centroid(c, scorer, beam=args.beam)
                syn[(label, g)] = s or med[(label, g)]
                if fold == 0:
                    chosen[f"{label}/{g}"] = {
                        "medoid": med[(label, g)],
                        "synth": s,
                        "synth_expected": round(sc, 4),
                    }

        vi = [x for x in inst if x[0] in set(va)]
        refs = [x[2] for x in vi]

        def mean(pick):
            hyps = [pick[(x[1], CLASSIFY[x[1]](x[2]))] for x in vi]
            uniq = list(dict.fromkeys(hyps))
            M = scorer.cross_matrix(uniq, refs).numpy()
            pos = {h: k for k, h in enumerate(uniq)}
            return statistics.fmean(M[pos[h]][j] for j, h in enumerate(hyps))

        note("L4  oracle 群 + medoid", mean(med))
        note("L4' oracle 群 + 合成中心句", mean(syn))

    print(f"合成中心句 vs medoid（{args.folds}-fold、真 BERTScore、beam={args.beam}）")
    print(f"異常實例 {len(inst)} 個\n")
    base = None
    for k, v in rows.items():
        m, s = statistics.fmean(v), statistics.pstdev(v)
        base = m if base is None else base
        print(f"{k:34s} {m:.4f} ±{s:.4f}  {m - base:+.4f}")

    print("\n第 0 折選出來的句子")
    for g, d in chosen.items():
        print(f"  [{g}]")
        print(f"    medoid : {d['medoid']}")
        print(f"    synth  : {d['synth']}  （期望 {d['synth_expected']}）")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"scores": rows, "fold0": chosen}, f, ensure_ascii=False, indent=2)
    print(f"\n已寫出 {args.out}")


if __name__ == "__main__":
    main()
