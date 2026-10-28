"""端到端產生提交檔：從官方測試影像一路跑到通過格式檢查的 JSON（docs/07 §五「單一可重現的管線」）。

    # 單一模型
    .venv-repro/bin/python scripts/run_pipeline.py --weights cache/weights/<三類 YOLO>.pt --note "說明"
    # 配方：各類別各自取最佳來源（例如 repro/recipes/s043.json 重現 S043）
    .venv-repro/bin/python scripts/run_pipeline.py --recipe repro/recipes/s043.json --note "說明"

配方的組成（`postprocess.compose`）：
- panel：panel 模型 `build()` 後的 solar_panel，去掉與最終異常框重疊的
- crack：裂痕模型 `build()` 後的 crack（含遠景不送裂痕）
- hotspot：依序合併多個來源，後面的只補與前面不重疊的框
    yolo：該模型自動放大預測中 hotspot、信心 ≥ conf
    dino：類別無關的模組模型（多邊形）切模組 → DINOv2 同圖對照分類器（`predict.py --variant yolo_dinoctx_L3`）
    dots：panel 模型在 IR 影像上的模組框 → 原始影像上的點狀熱點分數 ≥ conf（`src/pvvlm/hotdot.py`，不需訓練）
    modules：panel 模型在 IR 影像上的**每一片**模組（探針：估計熱點總數與模組框能框中的上限）
  每個來源可加 `"only": "false_color" | "gray"`：只用在假色（反查過的）或灰階 IR 影像（`normalize_manifest.json`）。
    ⚠️ Public 的成因類別有的只在灰階影像上有配對（S030、S031 各自只送一邊，文字分都是 0），換熱點時兩邊都要顧到
- `hotspot_cap`（可選）：`{"k": 3, "only": "false_color"}`——每張影像只留前 k 個熱點，其餘退回 solar_panel；
  排序依 yolo 來源中重疊框（IoU > .5）的最高信心，沒有 yolo 框的熱點排最後
- `hotspot_snap`（可選）：`{"min_cover": 0.5}`——每個熱點換成它覆蓋到的 panel 模型模組框（模組有 ≥ min_cover 落在熱點框內）；
  覆蓋到多片時（syn2 有 40% 的框大於模組 1.4 倍、一次框兩片）挑局部亮點最強（p99 − 平均，正規化後 IR）的那片。
  訓練集的熱點框都是單片模組（面積 ÷ panel 中位 95 分位 1.38），以「p99 − 平均」挑熱點模組的命中率 94.6%
- `norm_dir`、`norm_method`（可選）：測試 IR 的轉灰階版本，例如 `data/test_set_lum`＋`bt601`（官方 baseline 的亮度公式）；
  預設 `data/test_set_norm`＋`lut`（色盤反查）。非預設版本的預測快取檔名會加上資料夾名稱
- `"mode": "module_first"`（可選）：照競賽規則的順序「定位 → 分類 → 根因」——
    1. 定位：panel 模型在每張影像上框到的**所有**物件都當成模組（不管它判成哪一類），類別無關去重
    2. 分類：每片模組只判一次——EO 被裂痕框覆蓋 ≥ 一半 → crack（框蓋到多片取覆蓋比例最高的）；
       IR 被任一熱點來源覆蓋 ≥ 一半 → hotspot（框蓋到多片取「p99 − 平均」最高的）；其餘 solar_panel。
       蓋不到任何模組一半的異常框丟掉（輸出只能是模組）
    3. 根因：依最終結果用跨模態規則指定
  加 `"hotspot_classifier": {"type": "contrast", "thr": 2.3}` 時，IR 模組改由**模組本身的影像**判斷、不看任何偵測框：
    分數 = (p99 − 平均) ÷ 同圖所有模組該值的中位數（零訓練；官方分組驗證 of1 遠景原圖 F1 .911、假色模擬 .577，
    有訓練的分類器跨場景都崩，RESULTS.md §15.61），分數 ≥ thr → hotspot
    可加 `"only": "false_color"`：只在假色 IR 用分類器，灰階 IR 沿用熱點來源的框（保住只在灰階有配對的成因類別）
    `"combine"`：`replace`（預設，只看分數）／`and`（偵測器覆蓋且分數 ≥ thr）／`or`（任一成立）
- 理由句：依跨模態規則逐一指定
YOLO 預測依權重雜湊快取在 `cache/pipeline/<雜湊>[_imgsz]/`；DINOv2 步驟快取在 `cache/pipeline/dino_<雜湊>.json`。

步驟
----
1. 測試集 IR 正規化：假色 → 灰階（`scripts/normalize_ir.py`；已存在就略過）
2. YOLO 第一輪：768 輸入（`.venv-yolo`，`scripts/yolo_predict.py`）
3. YOLO 第二輪：依第一輪量到的模組大小逐張放大推論（`--adaptive`）
4. 後處理：`src/pvvlm/postprocess.py`——與離線交叉驗證（`scripts/official_cv.py`）**同一份規則**
5. 寫出提交檔、用官方 kit 的 `make_submission.py --check` 檢查、登記編號（`scripts/submissions.py`）

⚠️ YOLO 推論時 GPU 上不能同時有訓練（RESULTS.md §15.21：MPS 會靜默地回傳 0 個框；`yolo_predict.py` 會擋）。
"""
# ⚠️ 必須早於 numpy / torch / cv2（RESULTS.md §14.26）
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys

import cv2

KIT = os.environ.get("PVVLM_KIT_DIR", os.path.join("data", "evaluation_kit"))
YOLO_PY = os.path.join(".venv-yolo", "bin", "python")


def sh(cmd):
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def sha12(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:12]


def norm_suffix(norm_dir):
    """非預設的測試影像資料夾（例如亮度公式版 data/test_set_lum）→ 快取檔名後綴，避免誤用另一份影像的預測。"""
    name = os.path.basename(os.path.normpath(norm_dir))
    return "" if name == "test_set_norm" else f"_{name}"


def yolo_preds(weights, imgsz, device, images, sfx=""):
    """第一輪（imgsz）＋依模組大小自動放大的第二輪；依權重雜湊（＋影像資料夾後綴）快取。回傳 (first, pred)。"""
    tag = sha12(weights)
    work = os.path.join("cache", "pipeline", (tag if imgsz == 768 else f"{tag}_{imgsz}") + sfx)
    os.makedirs(work, exist_ok=True)
    p768, pad = os.path.join(work, "pred768.json"), os.path.join(work, "pred_ad.json")
    if not os.path.exists(p768):
        sh([YOLO_PY, "scripts/yolo_predict.py", "--weights", weights, "--images", images, "--out", p768,
            "--device", device, "--imgsz", str(imgsz)])
    if not os.path.exists(pad):
        k = imgsz / 768
        sh([YOLO_PY, "scripts/yolo_predict.py", "--weights", weights, "--images", images,
            "--adaptive", p768, "--out", pad, "--device", device, "--imgsz", str(imgsz),
            "--target-eo", f"{127.0 * k:.1f}", "--target-ir", f"{184.0 * k:.1f}"])
    return json.load(open(p768)), json.load(open(pad))


def dino_hotspots(src, device, norm_dir):
    """類別無關模組模型（多邊形、768、一輪）切模組 → DINOv2 同圖對照分類器；回傳 {key: [hotspot 物件]}。"""
    tag, sfx = sha12(src["module_weights"]), norm_suffix(norm_dir)
    out = os.path.join("cache", "pipeline", f"dino_{tag}{sfx}.json")
    if not os.path.exists(out):
        work = os.path.join("cache", "pipeline", f"{tag}_poly")
        os.makedirs(work, exist_ok=True)
        for name, glob_ in (("train", os.path.join("data", "train_set", "train", "*", "image", "*.jpg")),
                            ("test" + sfx, os.path.join(norm_dir, "*", "image", "*.jpg"))):
            p = os.path.join(work, f"{name}.json")
            if not os.path.exists(p):
                sh([YOLO_PY, "scripts/yolo_predict.py", "--weights", src["module_weights"], "--images", glob_,
                    "--shape", "poly", "--out", p, "--device", device])
        env = dict(os.environ, PVVLM_YOLO_CONF=str(src.get("module_conf", 0.5)), PVVLM_NO_REGISTER="1",
                   PVVLM_YOLO_PRED=os.path.join(work, "train.json") + ":" + os.path.join(work, f"test{sfx}.json"))
        cmd = [sys.executable, "-u", "scripts/predict.py", "--variant", src.get("variant", "yolo_dinoctx_L3"),
               "--test-dir", norm_dir, "--out", out]
        print("$ " + " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, env=env)
    d = json.load(open(out))
    return {k: [o for o in v if o["label"] == "hotspot"] for k, v in d.items()}


def contrast_scores(gray, polys):
    """每片模組的 (p99 − 平均) ÷ 同圖中位——熱點是「模組內有一塊比自己其他部分亮」且「比同圖其他模組突出」。"""
    import numpy as np

    loc = []
    for p in polys:
        mk = np.zeros(gray.shape, np.uint8)
        cv2.fillPoly(mk, [np.round(np.asarray(p)).astype(np.int32)], 1)
        v = gray[mk > 0].astype(np.float32)
        loc.append(float(np.percentile(v, 99) - v.mean()) if v.size else 0.0)
    loc = np.asarray(loc)
    return loc / (np.median(loc) + 1e-6) if len(loc) >= 2 else np.zeros(len(loc))


def module_first(panels, cracks, sources, keys, path_of, min_cover=0.5, dedup=0.5, classifier=None, converted=()):
    """競賽規則的順序：先框出每片模組，再逐片分類；回傳 (提交, 統計)。"""
    import numpy as np

    from pvvlm.official_score import to_polygon
    from pvvlm.postprocess import assign_reasons

    sub, st = {}, {"modules": 0, "crack": 0, "hotspot": 0, "drop_crack": 0, "drop_hot": 0}
    for k in keys:
        # 1. 定位：panel 模型的所有物件 → 模組（依輸出順序＝信心高者優先，類別無關去重）
        mods, mp = [], []
        for o in panels[k]:
            p = to_polygon(o["points"])
            if p is None or any(p.intersection(q).area > dedup * min(p.area, q.area) for q in mp):
                continue
            mods.append(o["points"])
            mp.append(p)
        label = ["solar_panel"] * len(mods)
        # 2. 分類
        if "/EO/" in k:
            boxes, kind = [o["points"] for o in cracks.get(k, []) if o["label"] == "crack"], "crack"
        else:
            boxes, kind = [o["points"] for src in sources for o in src.get(k, [])], "hotspot"
        gray, contrast = None, {}

        def local(j):
            nonlocal gray
            if j not in contrast:
                if gray is None:
                    gray = cv2.imread(path_of[k], cv2.IMREAD_GRAYSCALE)
                mk = np.zeros(gray.shape, np.uint8)
                cv2.fillPoly(mk, [np.round(np.asarray(mods[j])).astype(np.int32)], 1)
                v = gray[mk > 0].astype(np.float32)
                contrast[j] = float(np.percentile(v, 99) - v.mean()) if v.size else 0.0
            return contrast[j]

        for b in boxes:
            bp = to_polygon(b)
            cover = {j: bp.intersection(m).area / m.area for j, m in enumerate(mp)
                     if bp is not None and m.area > 0} if bp is not None else {}
            cand = [j for j, c in cover.items() if c >= min_cover]
            if not cand:
                st["drop_" + ("crack" if kind == "crack" else "hot")] += 1
                continue
            j = max(cand, key=(lambda j: cover[j]) if kind == "crack" else local)
            label[j] = kind
        if ("/IR/" in k and classifier and classifier.get("type") == "contrast"
                and (classifier.get("only") != "false_color" or os.path.basename(k) in converted)):
            sc = contrast_scores(cv2.imread(path_of[k], cv2.IMREAD_GRAYSCALE), mods)
            hot = [v >= classifier["thr"] for v in sc]
            det = [lab == "hotspot" for lab in label]
            comb = classifier.get("combine", "replace")
            pick = hot if comb == "replace" else ([a and b for a, b in zip(det, hot)] if comb == "and"
                                                  else [a or b for a, b in zip(det, hot)])
            label = ["hotspot" if x else "solar_panel" for x in pick]
        sub[k] = [{"label": lab, "points": m} for lab, m in zip(label, mods)]
        st["modules"] += len(mods)
        st["crack"] += label.count("crack")
        st["hotspot"] += label.count("hotspot")
    # 3. 根因
    assign_reasons(sub, lambda k: k.replace("/EO/", "/IR/") if "/EO/" in k else k.replace("/IR/", "/EO/"))
    return sub, st


def snap_hotspots(sub, panels, keys, path_of, min_cover=0.5):
    """熱點框 → panel 模型的單片模組框（就地修改），並重建該影像的 solar_panel（去掉與熱點重疊的模組）。

    成因句沿用原本的熱點（只改框、不改句子）：H2／H3 依模組數判定，重建 panel 會讓模組數跨過門檻而改句；
    裂痕的句子只看同編號 IR 有沒有熱點，對齊不改變這件事。
    """
    import numpy as np

    from pvvlm.geometry import iou
    from pvvlm.official_score import to_polygon

    for k in keys:
        if "/IR/" not in k:
            continue
        hs = [o for o in sub[k] if o["label"] == "hotspot"]
        mods = [o["points"] for o in panels[k] if o["label"] in ("solar_panel", "hotspot")]
        if not hs or not mods:
            continue
        gray = cv2.imread(path_of[k], cv2.IMREAD_GRAYSCALE)
        mp = [to_polygon(m) for m in mods]
        contrast = {}

        def local(j):
            if j not in contrast:
                mk = np.zeros(gray.shape, np.uint8)
                cv2.fillPoly(mk, [np.round(np.asarray(mods[j])).astype(np.int32)], 1)
                v = gray[mk > 0].astype(np.float32)
                contrast[j] = float(np.percentile(v, 99) - v.mean()) if v.size else 0.0
            return contrast[j]

        chosen = []
        for h in hs:
            hp = to_polygon(h["points"])
            cand = [j for j, m in enumerate(mp) if hp is not None and m is not None and m.area > 0
                    and hp.intersection(m).area / m.area >= min_cover]
            if not cand:
                chosen.append((h["points"], h.get("reason")))
                continue
            j = max(cand, key=local)
            if not any(iou(mods[j], c) > .5 for c, _ in chosen):
                chosen.append((mods[j], h.get("reason")))
        out = [o for o in sub[k] if o["label"] not in ("hotspot", "solar_panel")]
        out += [{"label": "solar_panel", "points": m} for m in mods if not any(iou(m, c) > .5 for c, _ in chosen)]
        out += [{"label": "hotspot", "points": c, "reason": r} for c, r in chosen]
        sub[k] = out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None, help="單一模型模式")
    ap.add_argument("--recipe", default=None, help="配方模式（repro/recipes/*.json）")
    ap.add_argument("--test-dir", default=os.path.join("data", "test_set"))
    ap.add_argument("--norm-dir", default=os.path.join("data", "test_set_norm"))
    ap.add_argument("--panel-conf", type=float, default=None)
    ap.add_argument("--anom-conf", type=float, default=None)
    ap.add_argument("--max-crack-scale", type=float, default=None)
    ap.add_argument("--device", default="mps", help="YOLO 推論裝置；GPU 正在訓練時用 cpu")
    ap.add_argument("--imgsz", type=int, default=768,
                    help="第一輪推論尺寸＝模型的訓練尺寸；自動放大的目標模組大小依 imgsz ÷ 768 等比例換算")
    ap.add_argument("--note", default="")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if bool(a.weights) == bool(a.recipe):
        sys.exit("--weights 與 --recipe 擇一")
    pvvlm.repro.pin_runtime()
    from pvvlm.postprocess import DEFAULTS, build, compose

    rc = json.load(open(a.recipe)) if a.recipe else {}
    a.norm_dir = rc.get("norm_dir", a.norm_dir)
    # 1. IR 正規化
    if not os.path.exists(os.path.join(a.norm_dir, "normalize_manifest.json")):
        sh([sys.executable, "scripts/normalize_ir.py", "--src", a.test_dir, "--dst", a.norm_dir,
            "--method", rc.get("norm_method", "lut")])
    images = os.path.join(a.norm_dir, "*", "image", "*.jpg")
    with open(os.path.join(KIT, "test_images.csv"), encoding="utf-8") as f:
        keys = [r["filename"] for r in csv.DictReader(f)]
    path_of = {k: os.path.abspath(os.path.join(a.norm_dir, k.split("test/", 1)[1])) for k in keys}
    widths = {k: cv2.imread(path_of[k], cv2.IMREAD_UNCHANGED).shape[1] for k in keys}
    pair_of = lambda k: k.replace("/EO/", "/IR/") if "/EO/" in k else k.replace("/IR/", "/EO/")  # noqa: E731
    modality_of = lambda k: "EO" if "/EO/" in k else "IR"  # noqa: E731

    def run_build(weights, imgsz, params):
        first, pred = yolo_preds(weights, imgsz, a.device, images, norm_suffix(a.norm_dir))
        missing = [k for k in keys if path_of[k] not in pred]
        if missing:
            sys.exit(f"YOLO 預測缺 {len(missing)} 張影像（例如 {missing[0]}）")
        return build({k: pred[path_of[k]] for k in keys}, {k: first[path_of[k]] for k in keys}, widths,
                     pair_of=pair_of, modality_of=modality_of, **params), pred

    # 2～4. 推論與後處理（與離線交叉驗證同一份規則）
    if a.weights:
        params = {k: (getattr(a, k) if getattr(a, k) is not None else v) for k, v in DEFAULTS.items()}
        sub, _ = run_build(a.weights, a.imgsz, params)
        desc = f"權重 {a.weights}（{sha12(a.weights)}）、參數 {params}"
    else:
        for part in [rc["panel"], rc["crack"]] + rc["hotspot"]:
            w = part.get("weights") or part.get("module_weights")
            if w and part.get("sha256") and sha12(w) != part["sha256"]:
                sys.exit(f"{w} 的 sha256 {sha12(w)} 與配方記錄的 {part['sha256']} 不符")
        pick = lambda p: {k: p.get(k, v) for k, v in DEFAULTS.items()}  # noqa: E731
        panels, _ = run_build(rc["panel"]["weights"], rc["panel"].get("imgsz", 768), pick(rc["panel"]))
        cracks, _ = run_build(rc["crack"]["weights"], rc["crack"].get("imgsz", 768), pick(rc["crack"]))
        sources, scored = [], []
        for src in rc["hotspot"]:
            if src["type"] == "dino":
                sources.append(dino_hotspots(src, a.device, a.norm_dir))
            elif src["type"] == "modules":
                sources.append({k: [{"label": "hotspot", "points": o["points"]} for o in panels[k]
                                    if o["label"] in ("solar_panel", "hotspot")] if modality_of(k) == "IR" else []
                                for k in keys})
            elif src["type"] == "dots":
                from pvvlm.hotdot import module_scores

                hot = {}
                for k in keys:
                    mods = [o["points"] for o in panels[k] if o["label"] in ("solar_panel", "hotspot")]
                    if modality_of(k) != "IR" or not mods:
                        hot[k] = []
                        continue
                    sc = module_scores(cv2.imread(os.path.join(a.test_dir, k.split("test/", 1)[1])), mods)
                    hot[k] = [{"label": "hotspot", "points": p} for p, c in zip(mods, sc) if c >= src["conf"]]
                sources.append(hot)
            else:
                _, pred = yolo_preds(src["weights"], src.get("imgsz", 768), a.device, images, norm_suffix(a.norm_dir))
                scored.append({k: [(d["q"], d["c"]) for d in pred[path_of[k]] if d.get("k") == 2] for k in keys})
                sources.append({k: [{"label": "hotspot", "points": d["q"]} for d in pred[path_of[k]]
                                    if d.get("k") == 2 and d["c"] >= src["conf"]] if modality_of(k) == "IR" else []
                                for k in keys})
        converted = set(json.load(open(os.path.join(a.norm_dir, "normalize_manifest.json")))["converted"])
        for i, src in enumerate(rc["hotspot"]):
            if src.get("only"):
                want = src["only"] == "false_color"
                sources[i] = {k: (v if (os.path.basename(k) in converted) == want else []) for k, v in sources[i].items()}
        if rc.get("mode") == "module_first":
            sub, st = module_first(panels, cracks, sources, keys, path_of, classifier=rc.get("hotspot_classifier"),
                                   converted=converted)
            print(f"先框模組、再分類：{st}")
        else:
            sub = compose(panels, cracks, sources, pair_of)
        if rc.get("hotspot_snap"):
            snap_hotspots(sub, panels, keys, path_of, rc["hotspot_snap"].get("min_cover", 0.5))
        if rc.get("hotspot_cap"):
            from pvvlm.geometry import iou
            from pvvlm.postprocess import assign_reasons

            cap = rc["hotspot_cap"]
            for k in keys:
                if cap.get("only") and (os.path.basename(k) in converted) != (cap["only"] == "false_color"):
                    continue
                hs = [o for o in sub[k] if o["label"] == "hotspot"]
                if len(hs) <= cap["k"]:
                    continue
                conf = lambda o: max([c for sc in scored for q, c in sc.get(k, []) if iou(o["points"], q) > .5] or [0.0])  # noqa: E731
                drop = sorted(hs, key=conf, reverse=True)[cap["k"]:]
                for o in drop:
                    o["label"] = "solar_panel"
                    o.pop("reason", None)
            assign_reasons(sub, pair_of)
        desc = f"配方 {a.recipe}"
    # 5. 寫檔、官方檢查、登記
    out = a.out or os.path.join("submissions", f"_pending_pipeline_{os.getpid()}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False, allow_nan=False)
    n = {c: sum(o["label"] == c for v in sub.values() for o in v) for c in ("solar_panel", "crack", "hotspot")}
    print(f"已寫出 {out}：{n}；{desc}")
    r = subprocess.run([sys.executable, os.path.join(KIT, "make_submission.py"), "--check", os.path.abspath(out),
                        "--test-images", os.path.abspath(os.path.join(KIT, "test_images.csv"))])
    if r.returncode != 0:
        sys.exit("官方格式檢查沒有通過")
    if a.out is None:
        sh([sys.executable, "scripts/submissions.py", "add", out, "--variant", "pipeline",
            "--note", f"run_pipeline：{desc}。" + a.note])


if __name__ == "__main__":
    main()
