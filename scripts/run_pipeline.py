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
- `panel.shape`、`crack.shape`（可選）：遮罩轉四邊形的方式，`quad`（DP 頂點，預設）或 `linefit`
  （四邊各擬合直線取交點，補回被圓角切掉的角；§15.65）；非預設值的快取資料夾加上 `_linefit`
- `gray_hot_drop_reasons`（可選）：`["H2"]`——灰階 IR 中成因是這些類別的熱點退回 solar_panel
  （S030：灰階熱點每片平均得分約 .10；H3／H1 只出現在灰階，要留著保住成因覆蓋，§15.102）
- `module_fill`（可選，module_first）：`{"min_frac": .5, "edge_frac": .2}`——前景中沒被任何框蓋到、大小像一片模組
  （碰影像邊界的半片下限放寬）且接近矩形的連通區補成 panel 框（`modules.fill_uncovered`，§15.85）
- `crack_cls`（可選，module_first）：`{"weights": ..., "sha256": ..., "thr": .9, "max_modules": 40}`——第二階段裂痕分類器
  （`src/pvvlm/crackcls.py`，Kaggle 訓練的 DINOv2-Base）機率 ≥ thr 的 panel 模組加判裂痕，只在模組數 ≤ max_modules 的 EO 影像（§15.96）
- `hotspot_shared_spot`（可選）：`{"tol": 6, "same": 4, "only": "false_color"}`——相鄰兩片熱點的最強亮點是同一個
  （落在暗縫上）時只留亮點較深入的那片（`modules.drop_shared_spots`，docs/11 §2.1 H-e）
- `module_split`（可選，module_first）：`{"max_contrast": 50, "ratio": 2.5}`——前景對比（p95 − p5）低於門檻的 IR
  （訓練 IR 的 1 分位 47），把面積 ≥ ratio 倍參考模組的合併大框切成網格（§15.71）
- `panel.blend`（可選，搭配 `shape: linefit`）：`{"EO": .75, "IR_gray": .75, "IR_false_color": 1.0}`——
  每個 linefit 四邊形與同一片的 DP 四邊形角點加權平均（權重是 linefit 的比例），依影像類型分開（§15.74）
- `panel.ensemble`（可選）：`{"weights": ..., "sha256": ..., "imgsz": ..., "alpha": .5}`——另一個 panel 模型
  （同樣的 linefit／DP 混合）與主模型的框角點加權平均：alpha × 主模型 ＋ (1 − alpha) × 另一個（IoU < .7 不動，§15.107）
- `panel.crack_shape`（可選，module_first）：裂痕模組改用這種四邊形（取該 panel 模型另一種形狀預測中 IoU 最高的框）；
  linefit 模組集合＋`"crack_shape": "quad"` ＝ 裂痕框與 DP 版逐一相同（§15.66）；
  `panel.crack_weights`（可選）：`{"weights": ..., "sha256": ..., "imgsz": ...}`——裂痕模組的四邊形改取自這個模型（§15.94）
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


def yolo_preds(weights, imgsz, device, images, sfx="", shape="quad"):
    """第一輪（imgsz）＋依模組大小自動放大的第二輪；依權重雜湊（＋影像資料夾後綴、遮罩轉四邊形的方式）快取。
    回傳 (first, pred)。shape：`quad`（DP 頂點，預設）或 `linefit`（四邊各擬合直線取交點，§15.65）。"""
    tag = sha12(weights)
    work = os.path.join("cache", "pipeline", (tag if imgsz == 768 else f"{tag}_{imgsz}") + sfx
                        + ("" if shape == "quad" else f"_{shape}"))
    os.makedirs(work, exist_ok=True)
    p768, pad = os.path.join(work, "pred768.json"), os.path.join(work, "pred_ad.json")
    if not os.path.exists(p768):
        sh([YOLO_PY, "scripts/yolo_predict.py", "--weights", weights, "--images", images, "--out", p768,
            "--device", device, "--imgsz", str(imgsz), "--shape", shape])
    if not os.path.exists(pad):
        k = imgsz / 768
        sh([YOLO_PY, "scripts/yolo_predict.py", "--weights", weights, "--images", images,
            "--adaptive", p768, "--out", pad, "--device", device, "--imgsz", str(imgsz), "--shape", shape,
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
    gray_of = lambda k: cv2.imread(path_of[k], cv2.IMREAD_GRAYSCALE)  # noqa: E731

    def run_build(weights, imgsz, params, shape="quad"):
        first, pred = yolo_preds(weights, imgsz, a.device, images, norm_suffix(a.norm_dir), shape)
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
        conv0 = set(json.load(open(os.path.join(a.norm_dir, "normalize_manifest.json")))["converted"])

        def build_panels(weights, imgsz):
            """panel 模型 → 每張影像的物件；有 `panel.blend` 時 linefit 與 DP 角點加權平均（§15.74）。"""
            from pvvlm.modules import blend_quads

            pans, _ = run_build(weights, imgsz, pick(rc["panel"]), rc["panel"].get("shape", "quad"))
            if rc["panel"].get("blend"):
                bl = rc["panel"]["blend"]
                alt, _ = run_build(weights, imgsz, pick(rc["panel"]), "quad")
                for k in keys:
                    kind = "EO" if modality_of(k) == "EO" else ("IR_false_color" if os.path.basename(k) in conv0 else "IR_gray")
                    pts = blend_quads([o["points"] for o in pans[k]], [o["points"] for o in alt[k]], bl.get(kind, 1.0))
                    pans[k] = [dict(o, points=q) for o, q in zip(pans[k], pts)]
            return pans

        panels = build_panels(rc["panel"]["weights"], rc["panel"].get("imgsz", 768))
        if rc["panel"].get("ensemble"):  # 另一個 panel 模型的框，角點加權平均（§15.107）
            from pvvlm.modules import blend_quads

            pe = rc["panel"]["ensemble"]
            if pe.get("sha256") and sha12(pe["weights"]) != pe["sha256"]:
                sys.exit(f"{pe['weights']} 的 sha256 與配方不符")
            other = build_panels(pe["weights"], pe.get("imgsz", 768))
            for k in keys:
                pts = blend_quads([o["points"] for o in panels[k]], [o["points"] for o in other[k]], pe["alpha"])
                panels[k] = [dict(o, points=q) for o, q in zip(panels[k], pts)]
        cracks, _ = run_build(rc["crack"]["weights"], rc["crack"].get("imgsz", 768), pick(rc["crack"]),
                              rc["crack"].get("shape", "quad"))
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
            from pvvlm.modules import module_first

            sub, st = module_first(panels, cracks, sources, keys, gray_of, classifier=rc.get("hotspot_classifier"),
                                   converted=converted,
                                   rgb_of=lambda k: cv2.imread(os.path.join(a.test_dir, k.split("test/", 1)[1])),
                                   split=rc.get("module_split"), fill=rc.get("module_fill"))
            print(f"先框模組、再分類：{st}")
            if rc.get("crack_cls"):  # 第二階段裂痕分類器：高信心的 panel 模組加判裂痕（§15.96）
                from pvvlm.crackcls import add_cracks, crack_probs
                from pvvlm.postprocess import assign_reasons

                cc = rc["crack_cls"]
                if cc.get("sha256") and sha12(cc["weights"]) != cc["sha256"]:
                    raise SystemExit(f"❌ {cc['weights']} 的 sha256 與配方不符")
                probs = crack_probs(sub, keys, lambda k: cv2.imread(os.path.join(a.test_dir, k.split("test/", 1)[1])),
                                    cc["weights"], cc.get("backbone", "facebook/dinov2-base"))
                n = add_cracks(sub, probs, cc["thr"], cc.get("max_modules", 40))
                assign_reasons(sub, pair_of)
                print(f"裂痕分類器加判：{n} 片")
            if rc["panel"].get("crack_shape"):
                from pvvlm.modules import reshape_labels

                cw = rc["panel"].get("crack_weights")  # 裂痕模組的四邊形取自另一個模型（§15.94）
                if cw and cw.get("sha256") and sha12(cw["weights"]) != cw["sha256"]:
                    raise SystemExit(f"❌ {cw['weights']} 的 sha256 與配方不符")
                alt, _ = run_build(cw["weights"] if cw else rc["panel"]["weights"],
                                   (cw or rc["panel"]).get("imgsz", 768), pick(rc["panel"]), rc["panel"]["crack_shape"])
                print(f"裂痕模組改用 {rc['panel']['crack_shape']} 四邊形：{reshape_labels(sub, alt, ('crack',))} 個")
        else:
            sub = compose(panels, cracks, sources, pair_of)
        if rc.get("hotspot_snap"):
            from pvvlm.modules import snap_hotspots

            snap_hotspots(sub, panels, keys, gray_of, rc["hotspot_snap"].get("min_cover", 0.5))
        if rc.get("hotspot_shared_spot"):  # 相鄰熱點共用同一亮斑只留一片（docs/11 §2.1 H-e）
            from pvvlm.modules import drop_shared_spots
            from pvvlm.postprocess import assign_reasons

            ss = rc["hotspot_shared_spot"]
            n = drop_shared_spots(sub, keys, lambda k: cv2.imread(os.path.join(a.test_dir, k.split("test/", 1)[1])),
                                  ss.get("tol", 6.0), ss.get("same", 4.0),
                                  converted if ss.get("only") == "false_color" else None)
            assign_reasons(sub, pair_of)
            print(f"共用亮斑的相鄰熱點退回：{n} 片")
        if rc.get("gray_hot_drop_reasons"):  # 灰階 IR 中指定成因類別的熱點退回 solar_panel（§15.102）
            from pvvlm.postprocess import SENT, assign_reasons

            want = {SENT[g] for g in rc["gray_hot_drop_reasons"]}
            n = 0
            for k in keys:
                if "/IR/" in k and os.path.basename(k) not in converted:
                    for o in sub[k]:
                        if o["label"] == "hotspot" and o.get("reason") in want:
                            o["label"] = "solar_panel"
                            o.pop("reason", None)
                            n += 1
            assign_reasons(sub, pair_of)
            print(f"灰階熱點退回（成因 {rc['gray_hot_drop_reasons']}）：{n} 片")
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
        if rc.get("refine_corner_min_side"):
            from pvvlm.corners import refine_corners

            labels = rc.get("refine_corner_labels", ("solar_panel", "crack"))
            for k, objects in sub.items():
                gray = cv2.imread(os.path.join(a.test_dir, k.split("test/", 1)[1]), cv2.IMREAD_GRAYSCALE)
                for obj in objects:
                    if obj["label"] in labels:
                        obj["points"] = refine_corners(gray, obj["points"], rc["refine_corner_min_side"])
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
