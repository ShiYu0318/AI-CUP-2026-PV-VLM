"""文字相似度：BERTScore 與可離線跑的代理指標。

官方用 BERTScore 的 F1，但沒公布模型版本。兩個實作：

`char_f1`      字元級貪婪配對的 F1。這其實就是「把 BERTScore 的 contextual
               embedding 換成 one-hot」的退化版，零相依、毫秒級，
               適合放在自駕迴圈裡當 gate。
`BertScorer`   真正的 BERTScore（預設 bert-base-chinese）。慢、要下載模型，
               用來**校準** char_f1 有沒有選錯方向。

⚠️ 用代理指標選方法之前，一定要先量兩者在候選集合上的排序相關性。
    沒量過就等於在用一把沒校準的尺——docs/02 §7 記錄了實測值。
"""
from __future__ import annotations

import collections


def char_f1(hyp: str, ref: str) -> float:
    """字元級 multiset F1（BERTScore 的 one-hot 退化版）。"""
    if not hyp or not ref:
        return 0.0
    a, b = collections.Counter(hyp), collections.Counter(ref)
    common = sum((a & b).values())
    if common == 0:
        return 0.0
    p, r = common / len(hyp), common / len(ref)
    return 2 * p * r / (p + r)


def bigram_f1(hyp: str, ref: str) -> float:
    """字元 bigram F1；比 char_f1 更在意語序，仍然零相依。"""
    if len(hyp) < 2 or len(ref) < 2:
        return char_f1(hyp, ref)
    a = collections.Counter(hyp[i : i + 2] for i in range(len(hyp) - 1))
    b = collections.Counter(ref[i : i + 2] for i in range(len(ref) - 1))
    common = sum((a & b).values())
    if common == 0:
        return 0.0
    na, nb = sum(a.values()), sum(b.values())
    p, r = common / na, common / nb
    return 2 * p * r / (p + r)


class BertScorer:
    """真正的 BERTScore F1。延後載入模型，沒用到就不會付下載成本。"""

    def __init__(self, model_name="bert-base-chinese", layer=None, device=None):
        self.model_name = model_name
        self.layer = layer
        self.device = device
        self._m = None
        self._t = None

    def _load(self):
        if self._m is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._t = AutoTokenizer.from_pretrained(self.model_name)
        self._m = AutoModel.from_pretrained(self.model_name, output_hidden_states=True).eval()
        if self.device:
            self._m = self._m.to(self.device)
        self._torch = torch

    def embed(self, texts):
        self._load()
        torch = self._torch
        enc = self._t(list(texts), return_tensors="pt", padding=True, truncation=True, max_length=128)
        if self.device:
            enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.no_grad():
            out = self._m(**enc)
        h = out.hidden_states[self.layer] if self.layer is not None else out.last_hidden_state
        h = h / h.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        return h, enc["attention_mask"]

    def score(self, hyps, refs):
        """回傳 F1 list。特殊 token 依 BERTScore 慣例排除。"""
        self._load()
        torch = self._torch
        H, hm = self.embed(hyps)
        R, rm = self.embed(refs)
        # 去掉 [CLS] / [SEP]
        hm = hm.clone()
        rm = rm.clone()
        for m in (hm, rm):
            m[:, 0] = 0
            m[torch.arange(m.size(0)), m.sum(1)] = 0
        sim = torch.bmm(H, R.transpose(1, 2))
        mask = hm.unsqueeze(2) * rm.unsqueeze(1)
        sim = sim.masked_fill(mask == 0, -1e4)
        p = (sim.max(dim=2).values * hm).sum(1) / hm.sum(1).clamp_min(1)
        r = (sim.max(dim=1).values * rm).sum(1) / rm.sum(1).clamp_min(1)
        f = 2 * p * r / (p + r).clamp_min(1e-9)
        return f.tolist()

    def __call__(self, hyp, ref):
        return self.score([hyp], [ref])[0]

    def pairwise(self, texts, batch=64):
        """回傳 N×N 的 BERTScore F1 矩陣。

        為什麼要這支：模板池只有 ~130 句，但 medoid 與階梯量測需要 N² 次比對。
        一句一句呼叫是 16k 次前向傳播（數小時）；先把 embedding 算一次、
        再用矩陣運算做 greedy matching，同樣的結果只要幾秒。
        2026-09-22 第一版就是踩了這個坑。
        """
        self._load()
        torch = self._torch
        embs, masks = [], []
        for i in range(0, len(texts), batch):
            h, m = self.embed(texts[i : i + batch])
            embs.append(h)
            masks.append(m)
        L = max(h.size(1) for h in embs)
        H = torch.cat([torch.nn.functional.pad(h, (0, 0, 0, L - h.size(1))) for h in embs])
        M = torch.cat([torch.nn.functional.pad(m, (0, L - m.size(1))) for m in masks]).clone()
        M[:, 0] = 0
        lens = M.sum(1)
        M[torch.arange(M.size(0)), lens] = 0
        n = len(texts)
        out = torch.zeros(n, n)
        for i in range(0, n, batch):
            a = H[i : i + batch]
            am = M[i : i + batch]
            sim = torch.einsum("aid,bjd->abij", a, H)
            mask = am[:, None, :, None] * M[None, :, None, :]
            sim = sim.masked_fill(mask == 0, -1e4)
            p = (sim.max(dim=3).values * am[:, None, :]).sum(2) / am.sum(1)[:, None].clamp_min(1)
            r = (sim.max(dim=2).values * M[None, :, :]).sum(2) / M.sum(1)[None, :].clamp_min(1)
            out[i : i + batch] = 2 * p * r / (p + r).clamp_min(1e-9)
        return out

    def cross_matrix(self, hyps, refs, batch=64):
        """回傳 len(hyps) × len(refs) 的 BERTScore F1 矩陣。

        合成中心句的搜尋需要「一批候選句 × 一組參考句」的分數。
        每個候選只嵌入一次、再用矩陣運算配對——
        一句一句呼叫是數萬次前向傳播。
        """
        self._load()
        torch = self._torch

        def pack(texts):
            es, ms = [], []
            for i in range(0, len(texts), batch):
                h, m = self.embed(texts[i : i + batch])
                es.append(h)
                ms.append(m)
            L = max(e.size(1) for e in es)
            H = torch.cat([torch.nn.functional.pad(e, (0, 0, 0, L - e.size(1))) for e in es])
            M = torch.cat([torch.nn.functional.pad(m, (0, L - m.size(1))) for m in ms]).clone()
            M[:, 0] = 0
            M[torch.arange(M.size(0)), M.sum(1)] = 0
            return H, M

        A, AM = pack(list(hyps))
        B, BM = pack(list(refs))
        out = torch.zeros(len(hyps), len(refs))
        for i in range(0, len(hyps), batch):
            a, am = A[i : i + batch], AM[i : i + batch]
            sim = torch.einsum("aid,bjd->abij", a, B)
            mask = am[:, None, :, None] * BM[None, :, None, :]
            sim = sim.masked_fill(mask == 0, -1e4)
            p = (sim.max(dim=3).values * am[:, None, :]).sum(2) / am.sum(1)[:, None].clamp_min(1)
            r = (sim.max(dim=2).values * BM[None, :, :]).sum(2) / BM.sum(1)[None, :].clamp_min(1)
            out[i : i + batch] = 2 * p * r / (p + r).clamp_min(1e-9)
        return out
