"""把 Kaggle notebook（kaggle/pv_train.ipynb）的輸出匯入本機快取，讓配方直接用（docs/12）。

    .venv-repro/bin/python scripts/kaggle_import.py <下載解壓後的輸出資料夾（內含 runs/）>

對每個做完的工作：
- 分類器（cls_crack、cls_hot）→ cache/kaggle_cls/<工作名>/（權重、官方折 out-of-fold 機率、驗證報告）
- 權重 → cache/weights/kg_<工作名>.pt（YOLO）或 .pth（RF-DETR）；印出 sha256 前 12 碼給配方用
- 測試集預測 → cache/pipeline/<sha12>[_<imgsz>]_test_set_lum[_linefit]/pred768.json、pred_ad.json
  （與 run_pipeline.yolo_preds 的快取路徑相同 → 配方的 panel／crack 權重指到這個檔就不會重跑推論）
- 官方折驗證集 → cache/ocv/of<k>/<orig|palette|zoom>/kg_<工作名>_<q|lf>/（離線評估腳本的 tag）
影像路徑改寫成本機絕對路徑（Kaggle 上是 /kaggle/input/... 或 /kaggle/working/ds/...）。
"""
import argparse
import glob
import hashlib
import json
import os
import shutil

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha12(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:12]


def remap(pred, to_path):
    out = {}
    for k, v in pred.items():
        p = to_path(k)
        assert os.path.exists(p), f"本機找不到對應影像：{k} → {p}"
        out[p] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--dest", default=REPO, help="寫入的根目錄（預設 repo；測試時指到暫存資料夾）")
    a = ap.parse_args()
    DEST = a.dest
    runs = glob.glob(os.path.join(a.src, "**", "runs", "*", "state.json"), recursive=True)
    assert runs, f"{a.src} 底下找不到 runs/*/state.json"
    for sp in sorted(runs):
        d = os.path.dirname(sp)
        name = os.path.basename(d)
        st = json.load(open(sp))
        if not st.get("infer_done"):
            print(f"{name}：尚未完成推論（{st}）→ 略過")
            continue
        job = json.load(open(os.path.join(d, "job.json"))) if os.path.exists(os.path.join(d, "job.json")) else {}
        if job.get("kind", "").startswith("cls"):  # 第二階段分類器：權重＋報告整個資料夾搬回
            dst = os.path.join(DEST, "cache", "kaggle_cls", name)
            if os.path.exists(dst):
                shutil.rmtree(dst)
            shutil.copytree(os.path.join(d, "cls"), dst)
            json.dump(st, open(os.path.join(dst, "state.json"), "w"), ensure_ascii=False, indent=1)
            print(f"{name}：分類器 → {os.path.relpath(dst, DEST)}")
            for k in ("cv_ap", "best_backbone", "report", "ism_val", "ours"):
                if k in st:
                    print(f"  {k}: {st[k]}")
            continue
        wsrc = os.path.join(d, st["weights_rel"])
        ext = os.path.splitext(wsrc)[1]
        wdst = os.path.join(DEST, "cache", "weights", f"kg_{name}{ext}")
        os.makedirs(os.path.dirname(wdst), exist_ok=True)
        shutil.copyfile(wsrc, wdst)
        tag = sha12(wdst)
        imgsz = job.get("imgsz", 1024 if ext == ".pt" else 768)
        base = tag if imgsz == 768 else f"{tag}_{imgsz}"
        print(f"{name}：權重 {os.path.relpath(wdst, DEST)}  sha256[:12]={tag}  imgsz={imgsz}")
        for shape in ("quad", "linefit"):
            for f in ("pred768.json", "pred_ad.json"):
                p = os.path.join(d, "preds", "test", shape, f)
                dst = os.path.join(DEST, "cache", "pipeline", base + "_test_set_lum" + ("" if shape == "quad" else "_linefit"))
                os.makedirs(dst, exist_ok=True)
                pred = remap(json.load(open(p)), lambda k: os.path.join(
                    REPO, "data", "test_set_lum", *k.split("/")[-3:]))
                json.dump(pred, open(os.path.join(dst, f), "w"))
            print(f"  測試集 {shape} → {os.path.relpath(dst, DEST)}")
        for p in sorted(glob.glob(os.path.join(d, "preds", "ocv_of*", "*", "pred768.json"))):
            s, shape = p.split(os.sep)[-3:-1]
            k, variant = s[len("ocv_of"):].split("_")
            local = os.path.join(REPO, "cache", "ocv", f"of{k}", variant)
            dst = os.path.join(DEST, os.path.relpath(local, REPO), f"kg_{name}_{'q' if shape == 'quad' else 'lf'}")
            os.makedirs(dst, exist_ok=True)
            for f in ("pred768.json", "pred_ad.json"):
                pred = remap(json.load(open(os.path.join(os.path.dirname(p), f))),
                             lambda key: os.path.join(local, os.path.basename(key)))
                json.dump(pred, open(os.path.join(dst, f), "w"))
            print(f"  官方折 of{k} {variant} {shape} → {os.path.relpath(dst, DEST)}")


if __name__ == "__main__":
    main()
