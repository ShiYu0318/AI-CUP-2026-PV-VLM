"""依跨模態情境把訓練集的 reason 分成成因群，並用官方尺算「句子 × 成因群」的單句分數 s（RESULTS.md §15.40）。

    .venv-repro/bin/python scripts/reason_groups.py

官方評分（evaluation kit README 第 7 節）：每個配對成功的 GT，s = reason 與「該 GT 所屬成因類別**每一句**
參考描述」的 BERTScore F1（bert-base-chinese、第 8 層、rescale）取**最高值**；類別內平均、再對類別取調和平均。
成因類別與參考描述不公開——這裡假設參考描述就是訓練集出現過的 reason，依跨模態情境分群：

  C1 裂痕・導電受損   同編號 IR 有熱點
  C2 裂痕・表面／外力 同編號 IR 沒有異常
  H1 熱點・模組板破裂 同編號 EO 有裂痕
  H4 熱點・電池片裂紋 同編號 EO 有裂痕、句子以電池片／裂紋為主
  H2 熱點・隱裂／電性 同編號 EO 沒有異常、面板多（遠景）
  H3 熱點・旁路二極體 同編號 EO 沒有異常、面板少（中等）
"""
# ⚠️ 必須早於 numpy / torch / cv2（RESULTS.md §14.26）
import pvvlm.repro  # noqa: F401  # isort: skip

import collections
import json

import numpy as np

B8 = 0.54756  # bert_score rescale_baseline/zh/bert-base-chinese.tsv 第 8 層的 F


def groups():
    from pvvlm.dataset import list_indices, load_split

    root = "data/train_set"
    idx = list_indices(root)
    E = load_split(root, idx, modality="EO")
    I = load_split(root, idx, modality="IR")
    stat = collections.defaultdict(lambda: [0, 0, []])
    for i in idx:
        eo, ir = E[(i, "EO")].shapes, I[(i, "IR")].shapes
        crack = any(s.label == "crack" for s in eo)
        hot = any(s.label == "hotspot" for s in ir)
        for s in eo:
            if s.label == "crack":
                st = stat[("crack", s.reason)]
                st[0 if hot else 1] += 1
                st[2].append(len(eo))
        for s in ir:
            if s.label == "hotspot":
                st = stat[("hotspot", s.reason)]
                st[0 if crack else 1] += 1
                st[2].append(len(ir))
    g = collections.defaultdict(dict)
    for (an, r), (yes, no, n) in stat.items():
        if an == "crack":
            k = "C1" if yes >= no else "C2"
        elif yes >= no:
            k = "H4" if r.startswith(("電池片", "單片", "熱點侷限", "熱訊號集中於該電池片", "該電池片", "該片電池")) else "H1"
        else:
            k = "H3" if np.median(n) < 40 else "H2"
        g[k][r] = yes + no
    return g


def main():
    from pvvlm.text_score import BertScorer

    g = groups()
    for k in sorted(g):
        top = max(g[k], key=g[k].get)
        print(f"{k}：{len(g[k])} 種、{sum(g[k].values())} 個；最常見「{top}」")
    sc = BertScorer(layer=8)
    cands = {
        "R1": "模組板破裂，破損已延伸並影響導電路徑。",
        "R2": "該片模組的板體破裂，損傷不僅止於表面。",
        "研判": "研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。",
    }
    for k in sorted(g):  # 每群出現最多次的句子也當候選
        cands[f"{k}常見"] = max(g[k], key=g[k].get)
    S = {}
    for name, sent in cands.items():
        for k in sorted(g):
            refs = list(g[k])
            f = np.array(sc.score([sent] * len(refs), refs))
            S[(name, k)] = float(((f - B8) / (1 - B8)).max())
    ks = sorted(g)
    print("\n單句分數 s（取該群參考描述的最高值）")
    print(" " * 10 + "".join(f"{k:>8s}" for k in ks))
    for name in cands:
        print(f"{name:10s}" + "".join(f"{S[(name, k)]:8.3f}" for k in ks))
    json.dump({"groups": {k: g[k] for k in g}, "cands": cands,
               "S": {f"{a}|{b}": v for (a, b), v in S.items()}},
              open("cache/text/reason_groups.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
