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
  scoring.py          評分重建（TIoU 與文字分）
  text_score.py       BERTScore 與代理指標
  scene.py            場景分群與交叉驗證切分
  palette.py          熱影像假色色盤 → 灰階
  pipeline.py         端到端管線（切分 → 分類 → 根因文字）
  variants.py         管線變體登錄表
  dino.py             預訓練視覺特徵的模組分類
  yolo_seg.py         讀取 YOLO 實例分割的預測
  repro.py            固定執行緒等可重現性設定
  experiment_log.py   實驗紀錄
  …                   其餘為各階段的元件

scripts/            指令列工具
  evaluate.py         交叉驗證評估
  predict.py          對測試集產生提交檔並做格式檢查
  submissions.py      提交紀錄（登記 LB 分數、產生紀錄文件）
  normalize_ir.py     測試集 IR 影像正規化
  yolo_data.py        轉成 YOLO 訓練格式
  yolo_train.py       訓練 YOLO 實例分割
  yolo_predict.py     YOLO 推論
  compose.py          組合多個來源的預測成一份提交
  envcheck.py         驗證環境是否逐位元可重現
  …                   其餘為分析與實驗用的腳本

tests/              單元測試
repro/              重現所需的資訊（套件版本、資料清單、模型版本、commit 對照）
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

官方資料解壓到 `data/`：

```
data/
  train_set/                       官方訓練集
  test_set/                        官方測試集
  author-kit_1012/                 官方 evaluation kit（test_images.csv、make_submission.py、評分說明）
  SolarDefectDataset_supplement/   資料集補充說明與 train_groups.csv（訓練影格的場景分組）
```

官方 Baseline（程式與權重，競賽頁下載）解壓到 `baseline/`，只用於比較實驗；它不在 repo 裡（見下方「致謝」）。

### 常用指令

```bash
# 單元測試
.venv-repro/bin/python -m pytest tests/ -q

# 交叉驗證評估某個管線變體
.venv-repro/bin/python scripts/evaluate.py --variant <變體名稱>

# 測試集 IR 影像正規化
.venv-repro/bin/python scripts/normalize_ir.py

# YOLO：準備資料、訓練、推論
.venv-repro/bin/python scripts/yolo_data.py --all --classes 3
.venv-yolo/bin/python scripts/yolo_train.py --data cache/yolo/all_3cls/data.yaml --name <名稱>
.venv-yolo/bin/python scripts/yolo_predict.py --weights <權重> --images '<影像 glob>' --out <輸出.json>

# 產生提交檔（自動做官方格式檢查、以編號命名並登記）
.venv-repro/bin/python scripts/predict.py --variant <變體名稱> --test-dir data/test_set_norm

# 登記上傳後的分數
.venv-repro/bin/python scripts/submissions.py lb <編號> <分數>
```

### 不在 repo 裡的東西

以下目錄只存在本機，已列在 `.gitignore`：

| 目錄 | 內容 |
|---|---|
| `data/` | 官方資料集 |
| `docs/` | 實驗紀錄、研究文件與提交紀錄 |
| `cache/` | 模型權重、特徵快取、中間預測 |
| `submissions/` | 產生的提交檔 |
| `runs/` | 訓練過程的輸出 |

程式碼註解裡提到的 `RESULTS.md §X`、`docs/0X` 等，指的就是 `docs/` 裡的文件。

---

## 致謝

- **AI CUP 2026 官方 Baseline**（競賽頁下載，不包含在本 repo）：用於比較實驗（`scripts/baseline_dets.py` 讀取它的偵測輸出）。
  本 repo 沒有複製其中任何程式碼或權重，只在獨立的虛擬環境中執行它的偵測器。其組成與授權：
  - `prb/`：PRB-FPN／YOLOv7 偵測器程式，GPL-3.0
  - `weights/qwen_reason/`：由 [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)（Apache-2.0）以本比賽訓練集微調而來
- 定位分的重建參考 [Yuliang-Liu/TIoU-metric](https://github.com/Yuliang-Liu/TIoU-metric)（CVPR 2019）
- 使用 [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)、
  [DINOv2](https://github.com/facebookresearch/dinov2)、
  [bert_score](https://github.com/Tiiiger/bert_score)
