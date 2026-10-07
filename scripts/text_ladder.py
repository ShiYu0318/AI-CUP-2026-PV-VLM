"""根因文字分的分數階梯：30% 權重那一半，天花板與可達點各在哪。

跑法：
    .venv/bin/python scripts/text_ladder.py --folds 4 --scorer bert

作法：`reason` 是一個小模板池（EO 49 句 / IR 80 句），所以先把**所有不重複句子**
的兩兩相似度算成一個矩陣，之後每一級的作答都只是查表。
（第一版一句一句呼叫 BERTScore，16k 次前向傳播、要跑好幾小時。）

每一級都是「模板庫只在訓練折上建、在驗證折上作答」，沒有洩漏。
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
from pvvlm.reasons import CLASSIFY, build_bank, group_priors
from pvvlm.text_score import BertScorer, bigram_f1, char_f1


def build_sim(texts, scorer):
    """{(hyp, ref): score}，用 index 查表。"""
    if scorer == "bert":
        M = BertScorer().pairwise(texts).tolist()
    else:
        fn = char_f1 if scorer == "char" else bigram_f1
        M = [[fn(h, r) for r in texts] for h in texts]
    return M


def medoid_idx(counter, pos, M):
    """群內 medoid：對群內每一句的加權平均相似度最高者。

    不是「出現次數最多的那一句」——評分函數是語意相似度，
    期望分數最高的是離群內每一句都近的中心句。
    """
    keys = [k for k in counter]
    if not keys:
        return None
    w = [counter[k] for k in keys]
    tot = sum(w)
    best, bs = None, -1.0
    for h in keys:
        s = sum(wi * M[pos[h]][pos[r]] for r, wi in zip(keys, w)) / tot
        if s > bs:
            best, bs = h, s
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/train_set")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--scorer", choices=["char", "bigram", "bert"], default="bert")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    idx = list_indices(args.root)
    S = load_split(args.root)
    has_crack = {i: any(s.label == "crack" for s in S[(i, "EO")].shapes) for i in idx}
    inst = [
        (i, sh.label, sh.reason, has_crack[i])
        for (i, m), s in S.items()
        for sh in s.shapes
        if sh.label in CLASSIFY and sh.reason
    ]

    texts = sorted({x[2] for x in inst})
    pos = {t: k for k, t in enumerate(texts)}
    M = build_sim(texts, args.scorer)

    rows = collections.OrderedDict()

    def note(name, v):
        rows.setdefault(name, []).append(v)

    for tr, va in kfold_splits(idx, k=args.folds):
        bank = build_bank(args.root, indices=set(tr))
        allc = collections.Counter()
        for lab in bank:
            for c in bank[lab].values():
                allc.update(c)
        g_med = medoid_idx(allc, pos, M)
        l_med = {
            lab: medoid_idx(sum(bank[lab].values(), collections.Counter()), pos, M) for lab in bank
        }
        grp_med = {(lab, g): medoid_idx(c, pos, M) for lab in bank for g, c in bank[lab].items()}
        pri = {lab: max(group_priors(bank, lab), key=group_priors(bank, lab).get) for lab in bank}

        vi = [x for x in inst if x[0] in set(va)]

        def mean(hyps):
            return statistics.fmean(M[pos[h]][pos[x[2]]] for h, x in zip(hyps, vi))

        note("L0 全部輸出同一句（全域 medoid）", mean([g_med] * len(vi)))
        note("L1 依 label 各一句", mean([l_med[x[1]] for x in vi]))
        note("L2 ＋各 label 的最大先驗群", mean([grp_med[(x[1], pri[x[1]])] for x in vi]))
        note(
            "L3 ＋跨模態規則（EO 有 crack → board_crack）",
            mean(
                [
                    grp_med[(x[1], "board_crack" if x[3] else "micro_crack")]
                    if x[1] == "hotspot"
                    else grp_med[(x[1], "structural")]
                    for x in vi
                ]
            ),
        )
        note("L4 oracle 群 + 群 medoid", mean([grp_med[(x[1], CLASSIFY[x[1]](x[2]))] for x in vi]))
        note("L5 oracle 原句（上界）", mean([x[2] for x in vi]))

    print(f"根因文字分階梯（{args.folds}-fold、scorer={args.scorer}）")
    print(f"異常實例 {len(inst)} 個、不重複模板 {len(texts)} 句\n")
    print(f"{'級別':46s} {'平均':>8s} {'±std':>8s} {'vs L0':>9s}")
    base = None
    for k, v in rows.items():
        m, s = statistics.fmean(v), statistics.pstdev(v)
        base = m if base is None else base
        print(f"{k:46s} {m:8.4f} {s:8.4f} {m - base:+9.4f}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
