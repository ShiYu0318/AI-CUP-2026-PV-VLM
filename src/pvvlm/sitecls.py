"""場地分類器：只用合成假色場地資料訓練的模組熱點分類器（scripts/synth_site.py、scripts/site_cls.py，RESULTS.md §15.97）。

    scores = site_scores(bgr, polys, "cache/weights/site_cls_v1.pt")   # 每片模組的熱點機率

輸入 `modules.module_inputs`（模組亮度、減同圖樣板的殘差）；CPU 推論（小型 CNN，結果可逐位元重現）。
真實訓練 IR（沒訓練過）：全部群組合併 AP .878（去樣板 .200）、零熱點群組誤報 76 片（去樣板 802）。
"""
from __future__ import annotations

import numpy as np

_MODELS = {}


def _net_cls():
    import torch.nn as nn
    import torch.nn.functional as F

    class Block(nn.Module):
        def __init__(self, cin, cout, stride):
            super().__init__()
            self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
            self.b1 = nn.BatchNorm2d(cout)
            self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
            self.b2 = nn.BatchNorm2d(cout)
            self.sk = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout)) \
                if stride != 1 or cin != cout else nn.Identity()

        def forward(self, x):
            return F.relu(self.b2(self.c2(F.relu(self.b1(self.c1(x))))) + self.sk(x))

    class MixStyle(nn.Module):
        """訓練時隨機混合同一批樣本的通道平均與標準差（Zhou 等 2021）；推論時不作用。"""

        def __init__(self, p=0.5, alpha=0.1):
            super().__init__()
            self.p, self.alpha, self.on = p, alpha, False

        def forward(self, x):
            import torch

            if not (self.training and self.on) or torch.rand(1).item() > self.p:
                return x
            b = x.size(0)
            mu = x.mean((2, 3), keepdim=True)
            sig = (x.var((2, 3), keepdim=True) + 1e-6).sqrt()
            xn = (x - mu) / sig
            lam = torch.distributions.Beta(self.alpha, self.alpha).sample((b, 1, 1, 1)).to(x.device)
            perm = torch.randperm(b, device=x.device)
            return xn * (lam * sig + (1 - lam) * sig[perm]) + (lam * mu + (1 - lam) * mu[perm])

    class SiteNet(nn.Module):
        def __init__(self, w=32):
            super().__init__()
            import torch

            self._torch = torch
            self.stem = nn.Sequential(nn.Conv2d(2, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU())
            self.body = nn.Sequential(Block(w, w, 1), Block(w, 2 * w, 2), Block(2 * w, 4 * w, 2), Block(4 * w, 8 * w, 2))
            self.mix = MixStyle()  # 沒有參數：權重檔格式不變（v9 起訓練時開啟，§15.113）
            self.head = nn.Linear(16 * w, 1)  # 全域平均 ‖ 全域最大（局部亮斑靠 max）

        def forward(self, x):
            h = self.stem(x)
            for i, blk in enumerate(self.body):
                h = blk(h)
                if i < 2:
                    h = self.mix(h)
            return self.head(self._torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1)).squeeze(1)

    return SiteNet


def SiteNet(w=32):  # noqa: N802  與舊程式相容的建構子
    return _net_cls()(w)


def load(weights, device="cpu"):
    import torch

    key = (weights, device)
    if key not in _MODELS:
        sd = torch.load(weights, map_location=device)
        m = SiteNet(int(sd["stem.0.weight"].shape[0])).to(device)  # 寬度由權重推回（v4 起可調，§15.103）
        m.load_state_dict(sd)
        m.eval()
        _MODELS[key] = m
    return _MODELS[key]


def site_scores(img, polys, weights, device="cpu", tta=False):
    """每片模組的熱點機率（sigmoid）。img：BGR 或灰階。
    tta：左右、上下翻轉共 4 個版本取平均（真實訓練 IR 合併 AP：v1 .878 → .907、v4 .865 → .913，§15.104）。"""
    import torch

    from .modules import module_inputs

    if not len(polys):
        return np.zeros(0)
    m = load(weights, device)
    x = module_inputs(img, polys)
    x = torch.as_tensor(x, dtype=torch.float32, device=device)
    views = (x, x.flip(3), x.flip(2), x.flip(2).flip(3)) if tta else (x,)
    with torch.no_grad():
        return np.mean([torch.sigmoid(m(v)).cpu().numpy() for v in views], 0).astype(float)


def inset_scores(image, polys, weights, scale):
    """Score the interior crop while retaining the same within-image peer context."""
    if not 0 < scale < 1:
        raise ValueError("inset scale must be in (0, 1)")
    inset = []
    for poly in polys:
        points = np.asarray(poly, dtype=np.float32)
        center = points.mean(axis=0)
        inset.append(center + scale * (points - center))
    return site_scores(image, inset, weights)


def site_rule_scores(image, polys, rule):
    weights = rule["weights"]
    models = weights if isinstance(weights, list) else [weights]
    views = [site_scores(image, polys, w, tta=rule.get("tta", False)) for w in models]
    scores = np.min(views, axis=0) if rule.get("require_all") else np.mean(views, axis=0)
    if "inset" in rule:
        scale, threshold = rule["inset"]["scale"], rule["inset"]["min_score"]
        for model in models:
            scores[inset_scores(image, polys, model, scale) < threshold] = -np.inf
    return scores
