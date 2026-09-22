"""根因文字分的分數階梯（30% 權重那一半的天花板在哪）。

跑法：
    .venv/bin/python scripts/text_ladder.py --folds 4 --scorer bert

每一級都是「在訓練折上建模板庫、在驗證折上作答」，沒有洩漏。
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics

from pvvlm.dataset import kfold_splits, list_indices, load_split
from pvvlm.reasons import CLASSIFY, build_bank, group_priors
from pvvlm.text_score import BertScorer, bigram_f1, char_f1


def medoid_of(counter, pair_score):
    keys = list(counter)
    if not keys:
        return None
    w = [counter[k] for k in keys]
    tot = sum(w)
    best, bs = None, -1
    for h in keys:
        s = sum(wi * pair_score(h, r) for r, wi in zip(keys, w)) / tot
        if s > bs:
            best, bs = h, s
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="train_set")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--scorer", choices=["char", "bigram", "bert"], default="bert")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.scorer == "bert":
        bs = BertScorer()

        def batch(hyps, refs):
            out = []
            for i in range(0, len(hyps), 128):
                out += bs.score(hyps[i : i + 128], refs[i : i + 128])
            return out

        pair = bs
    else:
        fn = char_f1 if args.scorer == "char" else bigram_f1

        def batch(hyps, refs):
            return [fn(h, r) for h, r in zip(hyps, refs)]

        pair = fn

    idx = list_indices(args.root)
    S = load_split(args.root)
    # 每個異常實例：(fold-key index, label, gt_reason, EO 同 index 是否有 crack)
    has_crack = {
        i: any(s.label == "crack" for s in S[(i, "EO")].shapes) for i in idx
    }
    inst = []
    for (i, m), s in S.items():
        for sh in s.shapes:
            if sh.label in CLASSIFY and sh.reason:
                inst.append((i, sh.label, sh.reason, has_crack[i]))

    rows = collections.defaultdict(list)
    for tr, va in kfold_splits(idx, k=args.folds):
        trs = set(tr)
        bank = build_bank(args.root, indices=trs)
        # 各級的作答器
        all_c = collections.Counter()
        for lab in bank:
            for g, c in bank[lab].items():
                all_c.update(c)
        global_med = medoid_of(all_c, pair)
        label_med = {
            lab: medoid_of(sum(bank[lab].values(), collections.Counter()), pair) for lab in bank
        }
        group_med = {
            (lab, g): medoid_of(c, pair) for lab in bank for g, c in bank[lab].items()
        }
        prior_group = {lab: max(group_priors(bank, lab), key=group_priors(bank, lab).get) for lab in bank}

        va_inst = [x for x in inst if x[0] in set(va)]
        refs = [x[2] for x in va_inst]

        def add(name, hyps):
            rows[name].append(statistics.fmean(batch(hyps, refs)))

        add("L0 全域單句", [global_med] * len(va_inst))
        add("L1 依類別各一句", [label_med[x[1]] for x in va_inst])
        add("L2 ＋最大先驗群", [group_med[(x[1], prior_group[x[1]])] for x in va_inst])
        add(
            "L3 ＋跨模態規則（EO 有裂→board_crack）",
            [
                group_med[(x[1], ("board_crack" if x[3] else "micro_crack"))]
                if x[1] == "hotspot"
                else group_med[(x[1], "structural")]
                for x in va_inst
            ],
        )
        add("L4 oracle 群 medoid", [group_med[(x[1], CLASSIFY[x[1]](x[2]))] for x in va_inst])
        add("L5 oracle 原句", refs)

    print(f"根因文字分階梯（{args.folds}-fold、scorer={args.scorer}、n={len(inst)} 個異常實例）")
    print(f"{'級別':42s} {'平均':>8s} {'±std':>8s}")
    base = None
    for k, v in rows.items():
        m = statistics.fmean(v)
        s = statistics.pstdev(v)
        if base is None:
            base = m
        print(f"{k:42s} {m:8.4f} {s:8.4f}   ({m - base:+.4f} vs L0)")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({k: v for k, v in rows.items()}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
