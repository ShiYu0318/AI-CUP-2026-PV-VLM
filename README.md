# AI CUP 2026 秋季賽：太陽能板瑕疵檢測與根因分析

無人機空拍的太陽能電廠影像，同一個場景有可見光（EO）與熱紅外（IR）兩種模態。系統要：

- 把畫面中**每一片模組**框成四邊形；
- 判斷每一片是正常（`solar_panel`）、**裂痕**（`crack`，只出現在 EO）或**熱點**（`hotspot`，只出現在 IR）；
- 為每一個異常寫一句中文**根因說明**。

分數 = 0.7 × F1_TIoU（三類平均，部分重疊給部分分）＋ 0.3 × F1_TEXT（BERTScore，各成因類別取調和平均）。

競賽頁面：[結合少樣本學習、資料生成與多模態視覺語言模型（VLM）之太陽能板瑕疵檢測與根因分析比賽](https://www.aidea-web.tw/topic/3c8ec48b-0dff-4b14-9b5e-d91bbb98c699)

## 結果

| 提交 | Public | crack | hotspot | panel | text |
|---|---:|---:|---:|---:|---:|
| S138（Public 最佳） | **0.8776** | .945 | .593 | .937 | 1.000 |
| S139（最後一次提交，Private 依此計分） | 0.8764 | .945 | .589 | .936 | 1.000 |

從 10 月初的 0.138 到 12 月初的 0.878，共上傳 109 份提交檔，每一份的方法、分數與重現資訊都在 [docs/SUBMISSIONS.md](docs/SUBMISSIONS.md)。

## 方法一覽

先框出每一片模組，再逐片分類，最後依跨模態規則寫成因。

| 部分 | 做法 |
|---|---|
| **模組定位** | YOLO26x-seg（1024 px，依模組大小自動放大到最多 3072 px）→ 遮罩直線擬合成四邊形，與 DP 四邊形角點混合 → 前景補框 → 與 YOLO26s 的角點平均 |
| **裂痕** | 三類 YOLO26n-seg 偵測，遠拍影像不送裂痕 → DINOv2-Base 第二階段分類器 ≥ .9 加判 → 亞像素角點校正 |
| **熱點（灰階 IR）** | DINOv2 同圖對照分類器 ∪ 以合成熱點增強訓練的 YOLO26n-seg |
| **熱點（假色 IR）** | 假色轉灰階 → 局部對比、點狀白點、**去樣板殘差**三道門檻 → **只用合成場地資料訓練的分類器**加判 |
| **成因文字** | 依「同編號的另一個模態有沒有異常」與模組數，判斷 5 個成因類別之一，輸出該類別的代表句 |

詳細設計與實驗見 [docs/](docs/README.md)。

## 幾個關鍵發現

1. **這不是小目標偵測，是逐片模組的三分類。** 異常的 GT 框是整片模組（同圖內面積比 1.05），影像在框外一律塗黑。
2. **成因文字由另一個模態決定。** IR 熱點該寫哪一種成因，幾乎完全由同編號的 EO 有沒有裂痕決定（99.4% 與 100%）。
   把「生成推理」換成「分類＋取代表句」後，F1_TEXT 從 .60 到 1.0，不需要 VLM。
3. **一條由資料分布推得的規則，勝過任何模型改動。** 訓練集的遠拍影像沒有任何裂痕；推論時遠拍不送裂痕，crack 從 .07 跳到 .84。
4. **熱點的分數差距來自一個沒有標註的場地。** 測試集有 200 張假色、遠拍的 IR，訓練集沒有對應資料，卻佔了 95% 以上的熱點預測。
   只用程序化合成的假色場地資料訓練的分類器，加判的那批每片平均得分 .50，hotspot 從 .52 到 .58。
5. **離線分數會騙人，要看 LB 上的每批平均得分。** F1 ≈ 2S ÷ (N + G)，一次只改一個變數，就能回推被改動那批預測準不準。
   在假色場地上，「離線較好、LB 較差」連續出現了四次。
6. **刪除比加判危險。** 每一次刪除熱點的嘗試，被刪的那批都比整體平均更準。

## 快速開始

```bash
python3.13 -m venv .venv-repro
.venv-repro/bin/pip install -r repro/requirements.txt
.venv-repro/bin/pip install -e . --no-deps
.venv-repro/bin/python -m pytest              # 44 個測試

# 資料請自行從競賽頁面下載，放到 data/（結構見 docs/06）
.venv-repro/bin/python scripts/normalize_ir.py --method bt601 --dst data/test_set_lum
.venv-repro/bin/python scripts/run_pipeline.py --recipe repro/recipes/s139.json --note "重現 S139"
```

權重檔不在 repo 裡（清單與 sha256 見 [repro/models.tsv](repro/models.tsv)）。完整的環境、訓練與驗證指令見 [docs/06 工程與重現](docs/06-工程與重現.md)。

## 專案結構

```
src/pvvlm/                 可匯入的函式庫
├── official_score.py      官方評分的逐條實作（evaluation kit 第 5～7 節）
├── geometry.py            多邊形面積、交集、IoU
├── dataset.py、scene.py   labelme 讀取、EO/IR 配對、場景分組切折
├── yolo_seg.py            YOLO 實例分割的預測讀取
├── postprocess.py         預測 → 提交物件：遠拍不送裂痕、四邊形、成因規則
├── modules.py             先框模組、再逐片分類：對比、點狀、去樣板、場地分類器、補框、角點混合
├── corners.py             亞像素角點校正
├── dino.py、pipeline.py   DINOv2 同圖對照的熱點分類
├── crackcls.py            第二階段裂痕分類器
├── sitecls.py             合成假色場地資料訓練的熱點分類器
├── hotdot.py              點狀熱點分數（不需要訓練）
├── palette.py             假色熱影像反查回灰階
├── text_score.py          BERTScore 與離線代理指標
└── repro.py               固定執行緒數，讓量測可重現

scripts/                   可執行的流程，用途見 scripts/README.md
├── run_pipeline.py        依配方從測試影像產生提交檔
├── official_cv.py         官方分組 4 折離線驗證
├── yolo_train.py、yolo_predict.py
├── synth_site.py、site_cls.py   合成假色場地資料、訓練場地分類器
└── submissions.py         提交紀錄（docs/submissions.csv）

kaggle/                    Kaggle 上的訓練 notebook（YOLO26x-seg、DINOv2 分類器）與 VLM 評審
tests/                     評分公式、幾何、切折、模組分類規則、提交紀錄
repro/                     依賴版本、資料與權重雜湊、訓練參數、每份提交的配方
docs/                      方法說明、實驗日誌、提交紀錄
```

## 外部資源

| 資源 | 用途 | 授權 |
|---|---|---|
| [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics) | 模組實例分割（COCO 預訓練權重起始） | AGPL-3.0 |
| [DINOv2](https://github.com/facebookresearch/dinov2)（small、base） | 熱點同圖對照分類、裂痕分類器骨幹 | Apache-2.0 |
| [bert-base-chinese](https://huggingface.co/google-bert/bert-base-chinese) | 離線計算 BERTScore | Apache-2.0 |
| [InfraredSolarModules](https://github.com/RaptorMaps/InfraredSolarModules) | 實驗用（未用於提交）：熱異常分類器預訓練 | MIT |
| [PV-HSD-2025](https://huggingface.co/datasets/MisakaMikoto128/PV-HSD-2025) 的 YOLOv8s 權重 | 實驗用（未用於提交）：外部熱點偵測器 | 僅限學術使用，不隨本 repo 散布 |
| [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | 實驗用（未用於提交）：零樣本熱點評審 | Apache-2.0 |

模型只用競賽訓練集與上述公開預訓練權重訓練，沒有用測試影像訓練。

## 致謝與授權

競賽由教育部指導，國立陽明交通大學智慧科學暨綠能學院承辦，於 AIdea 平台舉行。
競賽資料、官方 baseline 與課程教材不包含在本 repo 中，請依主辦單位的規定取得與使用。

本專案的程式碼以 [MIT License](LICENSE) 授權。
