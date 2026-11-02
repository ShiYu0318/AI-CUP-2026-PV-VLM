# scripts/ 索引

依用途分組。執行環境：🟦 `.venv-repro`（主管線、評分）、🟩 `.venv-yolo`（YOLO 訓練與推論）、🟧 `.venv-baseline`（官方 baseline）。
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
