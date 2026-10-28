# AI CUP 2026 秋季賽－結合少樣本學習、資料生成與多模態視覺語言模型（VLM）之太陽能板瑕疵檢測與根因分析比賽

<https://www.aidea-web.tw/topic/3c8ec48b-0dff-4b14-9b5e-d91bbb98c699>

英文名稱：*Solar Panel Defect Detection and Root Cause Analysis Competition Integrating Few-Shot Learning,
Data Generation, and Multimodal Vision-Language Models (VLMs)*

---

## 競賽介紹

### 任務

輸入是太陽能板陣列的空拍影像，分成兩種模態：

| 模態 | 說明 |
|---|---|
| **EO** | 可見光影像 |
| **IR** | 熱紅外影像 |

對每一張影像，系統要：

1. **定位**：把畫面中的每一片太陽能模組框成多邊形
2. **分類**：判斷每一片模組屬於 `solar_panel`（正常）、`crack`（裂痕）或 `hotspot`（熱點）
3. **根因分析**：為每一個異常（`crack`、`hotspot`）寫一句中文的根因說明

### 資料

- 訓練集：EO 與 IR 影像，以 index 成對提供，標註為 labelme 格式的多邊形、類別與根因文字
- 測試集：只有影像，需由參賽系統自動產生預測

### 評分

```
score = 0.7 × F1_TIoU + 0.3 × F1_TEXT
```

- **F1_TIoU（70%）**：`solar_panel`、`hotspot`、`crack` 三類各自計算 F1 後取平均。
  每個框依與標準答案的重疊程度給部分分數，框太大、蓋到相鄰模組會被扣分；
  同一個標準答案上的重複框只計一個，其餘仍計入分母
- **F1_TEXT（30%）**：只對「同影像、同類別、IoU ≥ 0.5」配對成功的異常計分。
  每個異常屬於一個（不公開的）成因類別，reason 與該類別參考描述的 BERTScore 取最高值；
  各成因類別先平均、再取調和平均，因此**任一成因類別完全沒有配對成功時，文字分為 0**

完整公式見官方 evaluation kit 的 README（第 5～7 節）。

### 賽制

| 項目 | 內容 |
|---|---|
| Public Leaderboard | 測試集的一部分影像；每日最多上傳 3 次；**不納入最終排名** |
| Private Leaderboard | 測試集的另一部分影像；2026/12/01～12/04 開放，每日最多上傳 3 次 |
| 最終排名 | Private 截止前的**最後一次**有效提交，並經程式碼與技術文件審查 |

### 提交格式

一個 JSON 檔，以測試影像路徑為 key，值為該影像的預測物件陣列：

```json
{
  "test/EO/image/test_001.jpg": [
    {"label": "solar_panel", "points": [[120.5, 88.0], [340.2, 85.1], [345.0, 300.7], [118.9, 305.2]]},
    {"label": "crack", "points": [[350.0, 84.0], [570.4, 82.3], [575.1, 298.0], [348.2, 300.9]],
     "reason": "模組板破裂，破損已延伸並影響導電路徑。"}
  ]
}
```

- `label`：`solar_panel` / `hotspot` / `crack`
- `points`：多邊形頂點，像素座標，原點在左上角
- `reason`：異常類別必填，`solar_panel` 會被忽略
- 沒有信心分數欄位：所有送出的物件都計入精確率的分母

官方的格式檢查工具在 evaluation kit 中（`make_submission.py --check`）。

---

## Repo 介紹

### 目錄結構

```
src/pvvlm/          核心函式庫
  dataset.py          讀取標註、EO／IR 配對
  geometry.py         多邊形面積、交集、IoU
  official_score.py   官方評分（依 evaluation kit 第 5～7 節逐條實作）
  postprocess.py      偵測結果 → 提交物件的後處理、多來源組合、成因句規則
  modules.py          先框模組、再逐片分類（競賽規則的順序）
  hotdot.py           點狀熱點分數（零訓練）
  text_score.py       BERTScore 與代理指標
  scene.py            場景分組與交叉驗證切分
  palette.py          熱影像假色色盤 → 灰階
  yolo_seg.py         讀取 YOLO 實例分割的預測
  dino.py             預訓練視覺特徵（DINOv2）的模組分類
  pipeline.py         切模組 → 分類的組裝
  variants.py         「切模組 → 分類」變體的登錄表
  repro.py            固定執行緒等可重現性設定

scripts/            指令列工具
  run_pipeline.py     端到端產生提交檔（單一模型或配方），並做格式檢查與登記
  official_cv.py      以官方評分做離線交叉驗證
  zoomval.py          縮小影像的驗證集（模擬測試集的遠景）
  predict.py          執行「切模組 → 分類」變體（DINOv2 熱點步驟）
  submissions.py      提交紀錄（登記 LB 分數、產生紀錄文件）
  normalize_ir.py     測試集 IR 影像正規化
  yolo_data.py        轉成 YOLO 訓練格式
  yolo_train.py       訓練 YOLO 實例分割
  yolo_predict.py     YOLO 推論（含依模組大小自動放大）
  synth_anomaly.py    合成異常樣本（資料增強）
  envcheck.py         驗證環境是否逐位元可重現
  …                   完整索引見 scripts/README.md

tests/              單元測試
baseline/           官方 Baseline 的原始碼與說明（權重不在 repo，從致謝的連結下載）
repro/              重現所需的資訊（套件版本、資料清單、模型版本、訓練參數、commit 對照）
  recipes/            配方：各類別各自取哪個模型（給 run_pipeline.py --recipe）
```

### 環境

專案使用兩個獨立的虛擬環境：

| 環境 | 用途 |
|---|---|
| `.venv-repro` | 主管線、評估、產生提交檔 |
| `.venv-yolo` | YOLO（Ultralytics）的訓練與推論 |

兩者分開，是為了避免 Ultralytics 帶入的套件版本影響主管線的可重現性。
套件版本鎖定在 `repro/requirements.lock.txt` 與 `repro/requirements.yolo.lock.txt`，
完整的建置與驗證步驟見 [`repro/README.md`](repro/README.md)。

```bash
python3.13 -m venv .venv-repro
PIP_USER=0 .venv-repro/bin/pip install -r repro/requirements.txt
PIP_USER=0 .venv-repro/bin/pip install -e . --no-deps

python3.13 -m venv .venv-yolo
PIP_USER=0 .venv-yolo/bin/pip install -r repro/requirements.yolo.lock.txt
```

### 資料放置

訓練集、測試集、evaluation kit 與資料集補充檔都從[競賽頁的上傳／下載區](https://www.aidea-web.tw/topic/3c8ec48b-0dff-4b14-9b5e-d91bbb98c699?focus=upload)取得，解壓到 `data/`：

```
data/
  train_set/                       官方訓練集
  test_set/                        官方測試集
  evaluation_kit/                  官方 evaluation kit（test_images.csv、make_submission.py、評分說明）
  SolarDefectDataset_supplement/   資料集補充說明與 train_groups.csv（訓練影格的場景分組）
  test_set_norm/                   （產生的）測試集 IR 轉灰階：假色色盤反查（scripts/normalize_ir.py）
  test_set_lum/                    （產生的）同上，用官方 baseline 的亮度公式（--method bt601）
```

`test_set_norm`、`test_set_lum` 由程式產生；未轉換的影像是指向 `test_set` 的硬連結，幾乎不佔空間。
⚠️ 不要搬動：測試集預測的快取以影像的絕對路徑為鍵，搬動後快取全部失效。

### 常用指令

```bash
# 單元測試
.venv-repro/bin/python -m pytest tests/ -q

# 以官方評分做離線交叉驗證
.venv-repro/bin/python scripts/official_cv.py --help

# 測試集 IR 影像正規化
.venv-repro/bin/python scripts/normalize_ir.py

# YOLO：準備資料、訓練、推論
.venv-repro/bin/python scripts/yolo_data.py --all --classes 3
.venv-yolo/bin/python scripts/yolo_train.py --data cache/yolo/all_3cls/data.yaml --name <名稱>
.venv-yolo/bin/python scripts/yolo_predict.py --weights <權重> --images '<影像 glob>' --out <輸出.json>

# 產生提交檔（自動做官方格式檢查、以編號命名並登記）
.venv-repro/bin/python scripts/run_pipeline.py --recipe repro/recipes/<配方>.json --note "說明"
.venv-repro/bin/python scripts/run_pipeline.py --weights <三類 YOLO 權重> --note "說明"

# 登記上傳後的分數
.venv-repro/bin/python scripts/submissions.py lb <編號> <分數>
```

### 不在 repo 裡的東西

以下目錄只存在本機，已列在 `.gitignore`：

| 目錄 | 內容 |
|---|---|
| `data/` | 官方資料集 |
| `docs/` | 實驗紀錄、研究文件與提交紀錄 |
| `cache/` | 模型權重、訓練紀錄、特徵快取、中間預測 |
| `submissions/` | 產生的提交檔 |
| `baseline/weights/` 等 | 官方 Baseline 的權重與訓練圖檔 |

程式碼註解裡提到的 `RESULTS.md §X`、`docs/0X` 等，指的就是 `docs/` 裡的文件。

---

## 致謝

- 官方 Baseline：[aicup_tutorial code.zip](https://www.aicup.tw/_files/archives/7fbdbf_18b591dc78024ea69c3e775c3e1f838c.zip?dn=aicup_tutorial%20code.zip)
- 使用 [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)、
  [DINOv2](https://github.com/facebookresearch/dinov2)、
  [bert_score](https://github.com/Tiiiger/bert_score)
