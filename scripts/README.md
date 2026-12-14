# scripts/ 索引

依用途分組。執行環境：🟦 `.venv-repro`（主管線、評分）、🟩 `.venv-yolo`（YOLO 訓練與推論）、🟧 `.venv-baseline`（官方 baseline，需自行從競賽頁取得，不在 repo 裡）。
腳本彼此以 `sys.path.insert(0, "scripts")` 互相引用，所以都放在同一層、不分子資料夾。

## 產生提交

| 腳本 | 環境 | 用途 |
|---|---|---|
| `run_pipeline.py` | 🟦 | **正式提交的唯一入口**：`--recipe repro/recipes/sNNN.json` 依配方從測試影像一路跑到通過格式檢查的 JSON，並登記編號 |
| `submissions.py` | 🟦 | 提交紀錄：登記（add）、LB 分數（lb）、作廢／撤銷（void／unvoid）、產生 `docs/SUBMISSIONS.md`（render） |
| `normalize_ir.py` | 🟦 | 測試集假色 IR → 灰階（`lut` 色盤反查、`bt601` 官方 baseline 的亮度公式） |
| `predict.py` | 🟦 | DINOv2 熱點步驟（`run_pipeline` 的 dino 來源會呼叫它） |
| `assign_reasons.py`、`graft.py` | 🟦 | 舊提交的手動工具：重新指定成因句、把某一類整批換成另一份提交的（新提交請用配方） |

## 模型訓練與推論

| 腳本 | 環境 | 用途 |
|---|---|---|
| `yolo_data.py` | 🟦 | 訓練標註 → YOLO 實例分割格式 |
| `synth_anomaly.py` | 🟦 | 合成異常、色盤增強（含 `palette_testlike` 假色模擬） |
| `yolo_train.py` | 🟩 | 訓練 YOLO26-seg（每個 epoch 自動更新曲線圖） |
| `yolo_predict.py` | 🟩 | YOLO 推論（含依模組大小自動放大） |
| `train_watch.py` | 🟩 | 訓練進度條、預計完成時間、曲線圖（`--watch 60`） |
| `module_crops.py` | 🟦 | 兩階段：每片模組切成 224×224 小圖（`--split official`） |
| `module_cls.py` | 🟩→🟦 | 兩階段：訓練 YOLO26-cls、驗證（推論在 🟩、指標交給 🟦 的 sklearn） |

## 熱點：場地分類器與合成資料

| 腳本 | 環境 | 用途 |
|---|---|---|
| `synth_site.py` | 🟦 | 程序化合成「假色場地」模組（晶格、桌台梯度、接線盒、反光、髒污）並貼上電池級熱點；`--v7` 起貼入訓練熱點的殘差形狀 |
| `site_cls.py` | 🟦 | 只用合成資料訓練的模組熱點分類器（train／eval）；可加 MixStyle、多份資料混合 |
| `fc_blob_adjust.py` | 🟦 | 假色 IR 的局部亮斑突出度，依分數刪除或加判熱點（LB 證實是反效果，留作紀錄，§15.122～§15.124b） |
| `hotspot_residual_cv.py`、`hotspot_views.py`、`final_hotspot_cv.py` | 🟦 | 熱點規則在官方分組與模擬假色上的離線比較 |
| `pvhsd_hotspots.py` | 🟩／🟦 | 以公開的 PV-HSD-2025 YOLOv8s-P1 權重偵測小熱斑（實驗用，未上線） |
| `ir_enhance.py` | 🟦 | 低對比灰階 IR 推論前的對比增強 |

## 裂痕與幾何

| 腳本 | 環境 | 用途 |
|---|---|---|
| `corner_refine_cv.py` | 🟦 | 大模組的亞像素角點校正在官方分組上的比較（最終只用在裂痕） |

## VLM 與 Kaggle

| 腳本 | 環境 | 用途 |
|---|---|---|
| `vlm_crops.py`、`vlm_judge.py`、`vlm_eval.py` | 🟦 | VLM（Qwen3-VL）零樣本熱點評審：產生鄰域裁切圖、推論、在有真值的訓練裁切上評估 |
| `kaggle_pack.py`、`kaggle_import.py` | 🟦 | 打包 Kaggle 訓練資料、匯入 `kaggle/pv_train.ipynb` 的輸出（YOLO26x-seg、DINOv2 裂痕分類器） |

## 驗證與分析

| 腳本 | 環境 | 用途 |
|---|---|---|
| `official_cv.py`、`official_cv.sh` | 🟦／🟩 | 官方評分＋官方分組（或場景折）的離線驗證；⚠️ **選模型用官方分組**，場景折有洩漏 |
| `error_breakdown.py` | 🟦 | 官方 TIoU 的損失拆解：漏框、框不緊、誤報、重複，與「只修一項」的 F1 |
| `zoomval.py` | 🟦 | 縮小的驗證集（模擬遠景小模組） |
| `yolo_sweep.py` | 🟦 | YOLO 信心門檻掃描 |
| `scenegroups.py` | 🟦 | 場景分組的門檻與驗收 |
| `reason_groups.py` | 🟦 | 訓練集成因句分群 → `cache/text/reason_groups.json` |
| `build_viewer.py` | 🟦 | 本機資料集瀏覽頁（`open cache/viewer/index.html`） |
| `baseline_dets.py` | 🟦 | 官方 baseline 偵測器的輸出轉成提交物件 |

## 環境與雜項

| 腳本 | 環境 | 用途 |
|---|---|---|
| `envcheck.py` | 🟦 | 兩個環境的數字是否逐位元相同（DINOv2 特徵、官方評分、BERTScore） |
| `make_mock_testset.py` | 🟦 | 用訓練集切出一份形狀完全像官方測試集的目錄（端到端冒煙測試） |
| `collect_references.py` | 🟦 | 整理各競賽 repo 文件裡的論文／GitHub 連結 |

核心邏輯放在 `src/pvvlm/`（可測試）；這裡的腳本只負責串接與指令列。先框模組再分類的邏輯在 `src/pvvlm/modules.py`。
