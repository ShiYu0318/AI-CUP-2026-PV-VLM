"""根因文字：模板庫、語意分群、檢索式作答。

實測的關鍵事實（2026-09-22，見 docs/01 §4）
-------------------------------------------
訓練集的 `reason` **不是自由文字，是一個小模板池**：

    EO crack    352 筆 →  49 種不重複字串
    IR hotspot  444 筆 →  80 種不重複字串

而且模板落在少數幾個語意群裡，群別**幾乎由影像證據決定**：

    IR hotspot 的「板體破裂」群   178 筆 → 其中 177 筆在同 index 的 EO 影像有 crack（P=0.994）
    IR hotspot 的「內部隱裂」群   161 筆 → 其中   0 筆在同 index 的 EO 影像有 crack（P=0.000）

也就是說：**IR 該寫哪一群的理由，由 EO 那一張圖有沒有裂痕決定。**
這把 30% 的文字分從「生成」問題變成「跨模態二元分類 + 模板檢索」問題。

⚠️ 這是**訓練集上的統計**，不是主辦方公布的規則。測試集若換了標註人員或
    換了模板池，這條關聯可能變弱。docs/02 §9 列了對應的保險做法。
"""
from __future__ import annotations

import collections
import glob
import json
import os

import numpy as np

#: IR hotspot 的三個語意群 + 未歸類
IR_GROUPS = {
    "board_crack": ("模組板破裂造成導電路徑受損、電阻上升", ("破裂", "破損", "龜裂", "碎裂", "裂損", "裂開")),
    "bypass_string": ("旁路二極體導通或電池串失效", ("旁路二極體", "電池串", "該串")),
    "micro_crack": ("內部隱裂或電性異常使局部電阻上升", ("隱裂", "電性異常", "接觸電阻", "接觸不良", "串聯電阻", "串接電阻")),
}
#: EO crack 的兩個語意群
EO_GROUPS = {
    "structural": ("破裂已波及內部導電結構", ("導電", "電流", "電性")),
    "surface": ("表層局部破損，範圍有限", ("表面", "表層", "外層", "局部")),
}


def classify_ir(reason: str) -> str:
    """把一句 IR 根因歸到語意群。順序有意義：旁路二極體優先於破裂。"""
    if any(k in reason for k in IR_GROUPS["bypass_string"][1]):
        return "bypass_string"
    if "模組板" in reason and any(k in reason for k in IR_GROUPS["board_crack"][1]):
        return "board_crack"
    if any(k in reason for k in IR_GROUPS["micro_crack"][1]):
        return "micro_crack"
    # 「裂紋造成導電路徑受損」這類沒寫「模組板」但講的是實體裂痕
    if any(k in reason for k in ("裂紋", "破裂", "裂損", "碎裂")):
        return "board_crack"
    return "micro_crack"


def classify_eo(reason: str) -> str:
    return "structural" if any(k in reason for k in EO_GROUPS["structural"][1]) else "surface"


CLASSIFY = {"crack": classify_eo, "hotspot": classify_ir}


def build_bank(root, indices=None):
    """從訓練標註蒐集模板池：{label: {group: Counter(reason -> 次數)}}。"""
    bank = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    for mod in ("EO", "IR"):
        for p in sorted(glob.glob(os.path.join(root, "train", mod, "label", "*.json"))):
            idx = os.path.basename(p)[:-5]
            if indices is not None and idx not in indices:
                continue
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            for s in d["shapes"]:
                r = s.get("reason")
                if s["label"] in CLASSIFY and r:
                    bank[s["label"]][CLASSIFY[s["label"]](r)][r] += 1
    return {k: dict(v) for k, v in bank.items()}


def medoid(bank, label, group, text_fn):
    """群內 medoid：對群內所有句子的平均相似度最高的那一句。

    為什麼不是用最常出現的那一句：BERTScore 給的是**語意相似度**，
    期望分數最高的是「離群內每一句都近」的中心句，不是「出現次數最多」的句子。
    兩者常常不同——這正是 AI-CUP-2026-GO 學到的「解碼要對齊評分函數」那一課。
    """
    cands = bank[label][group]
    if not cands:
        return None
    keys = list(cands)
    weights = [cands[k] for k in keys]
    total = sum(weights)
    best, best_s = None, -1.0
    for h in keys:
        s = sum(w * text_fn(h, r) for r, w in zip(keys, weights)) / total
        if s > best_s:
            best, best_s = h, s
    return best, best_s


def group_priors(bank, label):
    tot = {g: sum(c.values()) for g, c in bank[label].items()}
    n = sum(tot.values())
    return {g: v / n for g, v in tot.items()}


# ---------------------------------------------------------------------------
# 合成中心句：不從模板池裡挑，而是組一句「期望分數最高」的
# ---------------------------------------------------------------------------
#
# medoid 是「從池子裡挑一句」的上界（docs/01 §4.3 的 L4 = 0.8025）。
# 但評分是**語意相似度**，不要求答案出現在訓練集裡——
# 一句刻意寫成「群內平均」的合成句可能比群裡任何一句都高。
#
# 作法：把群內模板拆成子句，用 beam search 逐句拼接，
# 目標函數就是對群內分布的期望 BERTScore。
#
# ⚠️ 搜尋的目標函數必須與評分函數是**同一個**。用代理指標搜出來的句子
#    是在優化代理指標，不是優化分數。所以這支一律吃真 BertScorer。


def split_clauses(text):
    """把一句根因拆成子句。中文用逗號與句號切。"""
    out = []
    buf = ""
    for ch in text:
        buf += ch
        if ch in "，,。":
            s = buf.strip()
            if len(s) > 1:
                out.append(s)
            buf = ""
    s = buf.strip()
    if len(s) > 1:
        out.append(s)
    return out


def synth_centroid(templates, scorer, beam=8, max_clauses=4, max_chars=60,
                   candidates_per_step=40):
    """組一句對 `templates`（{句子: 次數}）期望 BERTScore 最高的句子。

    回傳 (句子, 期望分數)。`scorer` 需有 `cross_matrix(hyps, refs)`。
    """
    refs = list(templates)
    if not refs:
        return None, 0.0
    w = np.asarray([templates[r] for r in refs], dtype=float)
    w = w / w.sum()

    pool = []
    seen = set()
    for r in refs:
        for c in split_clauses(r):
            if c not in seen:
                seen.add(c)
                pool.append(c)
    pool = pool[:candidates_per_step * 2]
    if not pool:
        return None, 0.0

    def expected(hyps):
        M = scorer.cross_matrix(hyps, refs).numpy()
        return M @ w

    best_sent, best_score = None, -1.0
    beams = [("", 0.0)]
    for _ in range(max_clauses):
        cands = []
        for prefix, _ in beams:
            for c in pool:
                if c in prefix:
                    continue
                s = prefix + c
                if len(s) <= max_chars:
                    cands.append(s)
        if not cands:
            break
        cands = list(dict.fromkeys(cands))[: candidates_per_step * beam]
        scores = expected(cands)
        order = np.argsort(-scores)[:beam]
        beams = [(cands[i], float(scores[i])) for i in order]
        if beams[0][1] > best_score:
            best_sent, best_score = beams[0][0], beams[0][1]
        else:
            break  # 這一步沒有變好就停，多加子句只會稀釋
    return best_sent, best_score
