"""場景分組：同一個場景的影格必須留在交叉驗證的同一邊。

為什麼（RESULTS.md §15.5）
--------------------------
訓練集是無人機連續拍攝的影格，**一半以上的影像在訓練集裡有近乎重複的影格**。
依影像編號隨機切 k-fold，驗證影像有一半在訓練折裡找得到幾乎相同的影像——
CV 量到的大半是「認不認得看過的場景」。測試影像則幾乎全是新場景
（與訓練集最大相似度的中位只有 0.65）。

⚠️ image-disjoint 不等於 scene-disjoint。`kfold_splits` 只保證同一個 index 的
   EO 與 IR 不拆開，從來沒有檢查不同 index 之間是不是同一個場景。

相似度
------
48×40 灰階縮圖、去均值、單位化後的內積（餘弦相似度）。
同一個 index 的 EO 與 IR 是同時拍的，所以兩個模態**任一**超過門檻就算同場景。
"""
from __future__ import annotations

import hashlib
import os

import numpy as np

THUMB = (48, 40)


def _thumbs(paths):
    import cv2

    X = np.empty((len(paths), THUMB[0] * THUMB[1]), np.float32)
    for i, p in enumerate(paths):
        g = cv2.resize(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), THUMB,
                       interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        g -= g.mean()
        X[i] = g / (np.linalg.norm(g) + 1e-6)
    return X


def _cache_path(tag, indices):
    h = hashlib.sha256(("\n".join(sorted(indices)) + f"|{THUMB}").encode()).hexdigest()[:12]
    os.makedirs(os.path.join("cache", "scene"), exist_ok=True)
    return os.path.join("cache", "scene", f"scene_{tag}_{h}.npz")


def thumbnails(root, indices):
    """{"EO": (n, d), "IR": (n, d)}，順序與 `indices` 相同。結果快取在 cache/。"""
    from .dataset import image_path

    p = _cache_path("thumbs", indices)
    if os.path.exists(p):
        z = np.load(p)
        return {"EO": z["EO"], "IR": z["IR"]}
    out = {m: _thumbs([image_path(root, i, m) for i in indices]) for m in ("EO", "IR")}
    os.makedirs("cache", exist_ok=True)
    np.savez(p, **out)
    return out


def similarity_matrices(root, indices):
    """訓練影像兩兩之間的相似度（對角線設為 −1）。"""
    X = thumbnails(root, indices)
    S = {}
    for m in ("EO", "IR"):
        M = X[m] @ X[m].T
        np.fill_diagonal(M, -1.0)
        S[m] = M
    return S


def test_similarity(root, indices, test_dir=None):
    """每張測試影像與**整個訓練集**的最大相似度——分組 CV 要模擬的目標分布。"""
    import glob

    test_dir = test_dir or os.path.join(os.path.dirname(os.path.abspath(root)), "test_set")
    X = thumbnails(root, indices)
    out = {}
    for m in ("EO", "IR"):
        tp = sorted(glob.glob(os.path.join(test_dir, m, "image", "*.jpg")))
        out[m] = (_thumbs(tp) @ X[m].T).max(1) if tp else np.zeros(0)
    return out


def scene_groups(indices, S, tau):
    """相似度 > tau 的兩個 index 視為同場景，取連通分量。回傳 {index: 群組編號}。

    ⚠️ 連通分量有**鏈接效應**：A 像 B、B 像 C，A 與 C 就同群，即使 A、C 不像。
       門檻太低時會串成一個吞掉大半資料的超大群——呼叫端要檢查最大群的大小。
    """
    n = len(indices)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    M = np.maximum(S["EO"], S["IR"])
    ii, jj = np.nonzero(np.triu(M > tau, k=1))
    for a, b in zip(ii.tolist(), jj.tolist()):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    roots = {}
    return {indices[i]: roots.setdefault(find(i), len(roots)) for i in range(n)}


def stratified_group_kfold_splits(indices, groups, strata, k=4, seed=42):
    """分組 k 折，**同時平衡**影像數與各類異常的影像數。

    為什麼（RESULTS.md §15.6）
    --------------------------
    只依大小平衡時，異常會集中在少數場景（同一個實體熱點被連續影格拍了很多次），
    結果某一折熱點 70.6%、裂痕只有 4 個，另一折熱點只有 2.7%——
    那種折的逐類 F 幾乎全是雜訊，不能當尺用。

    `strata`：{index: (crack 有無, hotspot 有無)}。
    貪婪：群組依「異常量＋大小」由大到小，每次放進「加進去之後整體偏離最小」的那一折，
    偏離量 = Σ_維度 (該折的值 / 目標值)²，維度是（影像數、有裂痕影像數、有熱點影像數）。
    群組本身不能拆，所以不可能完美平衡——呼叫端應該印出各折的實際分布。
    """
    import random

    by_g = {}
    for i in indices:
        by_g.setdefault(groups[i], []).append(i)
    vec = {g: np.array([len(m), sum(strata[i][0] for i in m), sum(strata[i][1] for i in m)],
                       np.float64) for g, m in by_g.items()}
    total = sum(vec.values())
    target = np.maximum(total / k, 1.0)
    gs = list(by_g)
    random.Random(seed).shuffle(gs)
    gs.sort(key=lambda g: -float((vec[g] / target).sum()))
    fv = [np.zeros(3) for _ in range(k)]
    folds = [[] for _ in range(k)]

    def cost(f, v):
        after = [(fv[j] + (v if j == f else 0)) / target for j in range(k)]
        return sum(float(((a - 1.0) ** 2).sum()) for a in after)

    for g in gs:
        f = min(range(k), key=lambda j: cost(j, vec[g]))
        fv[f] = fv[f] + vec[g]
        folds[f].extend(by_g[g])
    allset = set(indices)
    return [(sorted(allset - set(f)), sorted(f)) for f in folds]


def group_kfold_splits(indices, groups, k=4, seed=42):
    """依場景群組切 k 折：**整個群組只能在訓練折或驗證折其中一邊**。

    群組大小差異很大，所以不是隨機分配，而是由大到小、每次放進目前最小的那一折，
    讓各折的影像數接近。`seed` 只決定同樣大小的群組之間的順序。
    回傳格式與 `dataset.kfold_splits` 相同：[(train_sorted, val_sorted), ...]。
    """
    import random

    by_g = {}
    for i in indices:
        by_g.setdefault(groups[i], []).append(i)
    gs = list(by_g)
    random.Random(seed).shuffle(gs)
    gs.sort(key=lambda g: -len(by_g[g]))            # 穩定排序：同大小保留洗牌後的順序
    folds = [[] for _ in range(k)]
    for g in gs:
        folds[min(range(k), key=lambda f: len(folds[f]))].extend(by_g[g])
    allset = set(indices)
    return [(sorted(allset - set(f)), sorted(f)) for f in folds]


#: 現行 gate 的切法（RESULTS.md §15.6）。改這兩個值等於換一把尺——要 bump GATE_VERSION。
DEFAULT_SPLIT = "scene"
DEFAULT_TAU = 0.90


def cv_splits(root, indices, k=4, seed=42, split=DEFAULT_SPLIT, tau=DEFAULT_TAU):
    """gate 與所有「要與 gate 相比」的腳本共用的交叉驗證切法。

    `split="scene"`：以近乎重複相似度（門檻 `tau`）分場景群組，再分層平衡異常（預設）。
    `split="index"`：舊的依編號隨機切——**有近乎重複影格的洩漏**，只為重現舊數字保留。

    ⚠️ 只要數字會被拿來跟 gate 比，就必須走這個函式——
       自己呼叫 `kfold_splits` 會得到另一組折，相減沒有意義（§14.37 的硬性檢查項）。
    """
    if split == "index":
        from .dataset import kfold_splits

        return kfold_splits(indices, k=k, seed=seed)
    if split != "scene":
        raise ValueError(f"未知的切法 {split!r}")
    from .dataset import load_split

    S = load_split(root, indices)
    strata = {i: (int(any(s.label == "crack" for s in S[(i, "EO")].shapes)),
                  int(any(s.label == "hotspot" for s in S[(i, "IR")].shapes))) for i in indices}
    groups = scene_groups(list(indices), similarity_matrices(root, list(indices)), tau)
    return stratified_group_kfold_splits(list(indices), groups, strata, k=k, seed=seed)


#: 官方 `train_groups.csv`（資料集補充檔）的 12 組 → 4 折。異常幾乎全集中在 G04（裂痕 310、熱點 216）、
#: G02（遠景熱點 190）、G01（裂痕 34）、G03（中景熱點 31），所以每折把一個含異常的大組**整個**拿出來，
#: 檢驗「沒看過這個場景時還抓不抓得到」（RESULTS.md §15.42）。
OFFICIAL_FOLDS = (
    ("G04",),                                  # F1：裂痕＋近拍熱點（H1／H4）
    ("G02", "G06", "G08", "G09", "G12"),       # F2：遠景（熱點 H2）
    ("G01", "G03"),                            # F3：近拍裂痕＋中景熱點（H3）
    ("G05", "G07", "G10", "G11"),              # F4：其餘
)
GROUPS_CSV = os.path.join("data", "SolarDefectDataset_supplement", "train_groups.csv")


def official_groups(path=GROUPS_CSV):
    import csv

    with open(path, encoding="utf-8") as f:
        return {r["frame_id"]: r["group"] for r in csv.DictReader(f)}


def official_cv_splits(indices, folds=OFFICIAL_FOLDS, path=GROUPS_CSV):
    """依官方分組切 4 折：回傳 [(train, val), ...]，順序同 `OFFICIAL_FOLDS`。"""
    grp = official_groups(path)
    idx = sorted(indices)
    out = []
    for fold in folds:
        va = [i for i in idx if grp[i] in fold]
        tr = [i for i in idx if grp[i] not in fold]
        out.append((tr, va))
    return out
