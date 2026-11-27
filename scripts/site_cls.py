"""場地分類器：只用合成資料（scripts/synth_site.py）訓練，判斷模組有沒有電池級熱點（RESULTS.md §15.97）。

    .venv-repro/bin/python scripts/site_cls.py train --data cache/synth_site/train.npz --val cache/synth_site/val.npz \\
        --out cache/weights/site_cls_v1.pt
    .venv-repro/bin/python scripts/site_cls.py eval --weights cache/weights/site_cls_v1.pt   # 真實訓練 IR（沒訓練過）

輸入 `modules.module_inputs` 的 [2, 80, 48]（模組亮度、減同圖樣板的殘差）。小型 CNN（4 段、殘差塊），MPS 上數分鐘。
真實驗證：訓練集 IR 全部影像、GT 模組框、熱點＝正類；逐群組 AUC ＋ 全部合併的 AP（量跨群組誤報），並列去樣板分數。
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))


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


class SiteNet(nn.Module):
    def __init__(self, w=32):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(2, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU())
        self.body = nn.Sequential(Block(w, w, 1), Block(w, 2 * w, 2), Block(2 * w, 4 * w, 2), Block(4 * w, 8 * w, 2))
        self.head = nn.Linear(16 * w, 1)  # 全域平均 ‖ 全域最大（局部亮斑靠 max）

    def forward(self, x):
        h = self.body(self.stem(x))
        return self.head(torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1)).squeeze(1)


def augment(x):
    """左右、上下翻轉（模組方向不固定）＋輕微整體縮放；兩個通道同步。"""
    if np.random.rand() < 0.5:
        x = x.flip(3)
    if np.random.rand() < 0.5:
        x = x.flip(2)
    return x * torch.empty(x.shape[0], 1, 1, 1, device=x.device).uniform_(0.8, 1.25)


def auc_ap(y, p):
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.asarray(y)
    if y.min() == y.max():
        return None, None
    return roc_auc_score(y, p), average_precision_score(y, p)


@torch.no_grad()
def predict(model, x, dev, bs=1024):
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        out.append(torch.sigmoid(model(torch.as_tensor(x[i:i + bs], dtype=torch.float32, device=dev))).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train(a):
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0)
    np.random.seed(0)
    d = np.load(a.data)
    x, y = d["x"], d["y"].astype(np.float32)
    v = np.load(a.val)
    model = SiteNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = a.epochs * (len(x) // a.bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps + 1, pct_start=0.1)
    pw = torch.tensor((1 - y.mean()) / y.mean(), device=dev).sqrt()  # 正樣本約 6%：用平方根權重
    for ep in range(a.epochs):
        model.train()
        perm = np.random.permutation(len(x))
        tot = 0.0
        for i in range(0, len(perm) - a.bs + 1, a.bs):
            idx = np.sort(perm[i:i + a.bs])
            xb = augment(torch.as_tensor(x[idx], dtype=torch.float32, device=dev))
            yb = torch.as_tensor(y[idx], device=dev)
            loss = F.binary_cross_entropy_with_logits(model(xb), yb, pos_weight=pw)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
            tot += float(loss)
        p = predict(model, v["x"], dev)
        auc, ap = auc_ap(v["y"], p)
        print(f"epoch {ep + 1}/{a.epochs} loss {tot / max(1, len(perm) // a.bs):.4f} 合成驗證 AUC {auc:.4f} AP {ap:.4f}", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    torch.save(model.state_dict(), a.out)
    print("→", a.out)


def real_eval(a):
    """真實訓練 IR：逐群組 AUC、合併 AP；與去樣板分數並列。"""
    import cv2

    from pvvlm.modules import module_inputs, template_scores

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = SiteNet().to(dev)
    model.load_state_dict(torch.load(a.weights, map_location=dev))
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open("data/SolarDefectDataset_supplement/train_groups.csv"))}
    rows = []
    for p in sorted(glob.glob("data/train_set/train/IR/label/*.json")):
        i = os.path.basename(p)[:-5]
        sh = [s for s in json.load(open(p, encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
        if len(sh) < 2:
            continue
        img = cv2.imread(f"data/train_set/train/IR/image/{i}.jpg")
        polys = [s["points"] for s in sh]
        s_net = predict(model, module_inputs(img, polys), dev)
        s_t = template_scores(img, polys)
        for s, a1, a2 in zip(sh, s_net, s_t):
            rows.append((grp[i], int(s["label"] == "hotspot"), float(a1), float(a2)))
    g = np.array([r[0] for r in rows])
    y = np.array([r[1] for r in rows])
    sn = np.array([r[2] for r in rows])
    st = np.array([r[3] for r in rows])
    print(f"{'群組':6s} {'熱點':>5s} {'模組':>6s}  場地分類器 AUC  去樣板 AUC")
    for gg in sorted(set(g)):
        m = g == gg
        a1, _ = auc_ap(y[m], sn[m])
        a2, _ = auc_ap(y[m], st[m])
        print(f"{gg:6s} {y[m].sum():5d} {m.sum():6d}  {'-' if a1 is None else f'{a1:.4f}':>13s}  {'-' if a2 is None else f'{a2:.4f}':>10s}")
    a1, p1 = auc_ap(y, sn)
    a2, p2 = auc_ap(y, st)
    print(f"全部合併（跨群組）：場地分類器 AUC {a1:.4f} AP {p1:.4f} ｜ 去樣板 AUC {a2:.4f} AP {p2:.4f}")
    # 零熱點群組的高分誤報：取「全部熱點都能召回」的最低門檻，算零熱點群組有多少片超過
    for name, s in (("場地分類器", sn), ("去樣板", st)):
        thr = np.percentile(s[y == 1], 10)
        zero = np.isin(g, [gg for gg in set(g) if y[g == gg].sum() == 0])
        print(f"{name}：熱點 10 分位門檻 {thr:.3f} 下，零熱點群組誤報 {int((s[zero] >= thr).sum())} / {int(zero.sum())} 片")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--data", default="cache/synth_site/train.npz")
    ap.add_argument("--val", default="cache/synth_site/val.npz")
    ap.add_argument("--out", default="cache/weights/site_cls_v1.pt")
    ap.add_argument("--weights", default="cache/weights/site_cls_v1.pt")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=256)
    a = ap.parse_args()
    train(a) if a.cmd == "train" else real_eval(a)


if __name__ == "__main__":
    main()
