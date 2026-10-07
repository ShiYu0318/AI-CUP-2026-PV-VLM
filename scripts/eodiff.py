"""兩個變體的 **EO 預測**真的不同嗎？在同一個行程內建兩次，直接比對。

    .venv/bin/python scripts/eodiff.py

為什麼需要這支（RESULTS.md §14.22）
------------------------------------
`count_rows_rel_L3` 與 `count_rows_rel_e2eir_L3` 的可執行程式碼**只差
IR 門檻那一段**，`_finish` 對 EO 只用 `th["EO"]`，配對是逐類別的，
`classes` 是固定常數，兩次 gate 之間共享程式碼一行都沒動
（`git diff bb3f221 6e7a9ed -- src/` 只有新增函式）。
**所以 EO 專屬的 `crack` 應該逐位元相同。但兩次 gate 的結果不同。**

已經否掉的解釋：
- 元件不確定性 → `scripts/determinism.py` 六項全部逐位元相同
- JSON 張冠李戴 → folds/seed/clf_seed 與時間戳都核對過
- 共享程式碼被改 → git diff 確認只有新增

⚠️ `determinism.py` 有一個缺口：它在**同一個行程內**訓練兩次，
   沒有測到跨行程的重現性。兩次 gate 是兩個行程。

這一支把兩個變體建在**同一個行程**裡並比對 EO 輸出，分辨：

    EO 完全相同 → 差異來自跨行程的某個東西（那才是要找的）
    EO 不同     → 存在我還沒找到的耦合，而且它在同一行程內就重現得出來
"""
from __future__ import annotations

# ⚠️ **必須早於 numpy / torch / cv2 的 import**：固定執行緒數，
#    否則同一份輸入在不同機器負載下會給出不同的數字（RESULTS.md §14.26）。
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/train_set")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--n-val", type=int, default=60)
    args = ap.parse_args()

    from pvvlm.dataset import image_path, kfold_splits, list_indices
    from pvvlm.variants import VARIANTS

    idx = list_indices(args.root)
    tr, va = kfold_splits(idx, k=args.folds)[0]
    vals = sorted(va)[: args.n_val]

    out = {}
    for name in ("count_rows_rel_L3", "count_rows_rel_e2eir_L3"):
        print(f"建 {name} …", flush=True)
        pipe = VARIANTS[name](root=args.root, train_indices=set(tr), seed=0)
        rows = []
        for i in vals:
            eo, ir = pipe.predict_pair(image_path(args.root, i, "EO"),
                                       image_path(args.root, i, "IR"))
            rows.append([(p.label, tuple(tuple(map(float, pt)) for pt in p.points))
                         for p in eo])
        out[name] = rows
        n_crack = sum(1 for r in rows for lab, _ in r if lab == "crack")
        n_box = sum(len(r) for r in rows)
        print(f"  EO：{n_box} 個框、其中 crack {n_crack} 個", flush=True)

    a, b = out["count_rows_rel_L3"], out["count_rows_rel_e2eir_L3"]
    same_box = same_lab = 0
    diff_imgs = []
    for k, (ra, rb) in enumerate(zip(a, b)):
        qa = [q for _, q in ra]
        qb = [q for _, q in rb]
        la = [l for l, _ in ra]
        lb = [l for l, _ in rb]
        if qa == qb:
            same_box += 1
        if la == lb:
            same_lab += 1
        if qa != qb or la != lb:
            diff_imgs.append((vals[k], qa == qb, la == lb))

    print(f"\n比對 {len(a)} 張 EO：")
    print(f"  框完全相同的影像：{same_box}/{len(a)}")
    print(f"  標籤完全相同的影像：{same_lab}/{len(a)}")
    if diff_imgs:
        print(f"  前幾張有差的：{diff_imgs[:8]}")
    print("\n讀法：兩者都是滿分 → EO 在同一行程內是相同的，"
          "\n      兩次 gate 的差異來自**跨行程**的某個東西（下一步往那裡找）。"
          "\n      有差 → 存在尚未找到的耦合，而且它在同一行程內就重現得出來。")


if __name__ == "__main__":
    main()
