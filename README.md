# AI CUP 2026 秋季賽－結合少樣本學習、資料生成與多模態視覺語言模型（VLM）之太陽能板瑕疵檢測與根因分析比賽

<https://www.aidea-web.tw/topic/3c8ec48b-0dff-4b14-9b5e-d91bbb98c699>

給一張太陽能板的可見光（EO）或熱紅外（IR）影像，把畫面裡每一片模組框成多邊形、
判斷哪幾片是裂的／發熱的，並替每個異常寫一句中文根因說明。

```
F1 = 0.7 × F1_TIoU（定位）+ 0.3 × F1_TEXT（BERTScore）      官方 baseline 0.6523
```

> 📁 **實驗紀錄與研究文件保留在本機 `docs/`，不在這個 repo 裡。**
> 程式碼註解裡的 `docs/01 §X` / `RESULTS.md §X` 指的就是那些文件。
> 這個 repo 公開的是**方法與實作**；哪些方向試過、各值多少分，屬於競賽過程紀錄。

## 三個決定解法方向的實測發現

三個都是在官方訓練集上量出來的，而且三個都推翻了對這個競賽最自然的直覺反應。

### 1. 影像已經被前處理成「只留模組、其餘塗黑」

**標註多邊形之外的前景像素比率 = 0.000**（兩個模態、40 張抽樣都一樣）。

定位任務因此**不含「在雜亂背景裡找面板」**這一段——而那通常是最難的一段。
剩下的難點只有「把黏在一起的連通區切成單片模組」。
一個門檻 + 連通區 + 四邊形擬合的**零訓練**做法，4 ms/圖 就有分數。

### 2. `crack` / `hotspot` 框的是整片模組，不是瑕疵本身

異常框面積 ÷ **同一張圖**的 panel 中位面積 = **1.05**（EO）／**0.97**（IR）。

所以這不是小目標偵測，是**逐模組的三分類**：
`solar_panel` / `crack` / `hotspot` 是同一種物件（一片模組）的三個狀態。
訓練集也因此從 1,046 張影像變成 **56,606 個樣本**。

> ⚠️ 用**全資料集**的中位面積去比會得到「異常框是 panel 的 20 倍」的錯誤結論。
> 那是 Simpson's paradox——有瑕疵的影像剛好都是近距離拍的。**必須在同一張圖內比。**

### 3. 根因文字是模板池，不是自由文字——所以不要為它蓋 VLM

`reason` 只有 **49**（EO）／**80**（IR）種不重複字串，而且落在少數語意群裡。
BERTScore（`bert-base-chinese`、4-fold、無洩漏）的分數階梯：

| 級別 | BERTScore | 換算最終分 |
|---|---:|---:|
| 全部輸出同一句 | **0.7562** | 0.2269 ← 白送 |
| ＋跨模態規則（EO 有 crack → IR 寫「板體破裂」群） | 0.7918 | +0.0107 |
| oracle 群 medoid | 0.8025 | +0.0139 |
| oracle 原句 | 1.0000 | +0.0731 ← 資訊上不可達 |

**30% 的權重裡，可操作的只有 1.4 個百分點。** 70% 的定位分才是戰場。

跨模態規則本身也是量出來的：IR hotspot 的「板體破裂」語意群
**177/178** 在同 index 的 EO 影像有 crack；「內部隱裂」群 **0/161**。

## 目前的管線

```
影像 ─▶ 前景門檻 ─▶ 連通區 ─▶ 切分 ─▶ 四角精修 ─▶ 逐模組分類 ─▶ 根因模板檢索 ─▶ 提交檔
           ▲          ▲        ▲        (CNN)      (GBDT+CNN)        ▲
           └──────────┴────────┴──────────┴────────────┴─────────────┘
                 每一段的參數與模型全部只在**訓練折**上擬合
```

**兩個學習式元件都是在古典方法連續失敗之後才加的，而且都只做「精修」不做「取代」：**

| 段 | 古典嘗試 | 之後加的學習式元件 | 增益 |
|---|---:|---|---:|
| 切分 | **6 個全敗** | 四角精修 CNN（48×48 crop → 8 個角點位移） | +0.0042 |
| 分類 | **5 個全敗** | crop CNN 與手工特徵 GBDT 的機率集成 | +0.0046 |
| 兩者 | — | 精修改成 3 seed 集成 | +0.0022 |

順序不是偶然：**先用古典方法把問題的形狀量清楚，模型才知道要學什麼。**
四角精修之所以有效，是因為診斷顯示失敗模式是
「99.9% 的 GT 都有被框到、但 19.5% 的 IoU 落在 0~0.5」——
位置大致對、不夠準，那正是「精修」這個形狀。

**分模態擬合的不只是參數，還有「用哪個演算法」**。實測兩個模態的最佳切分方法相反：

| 切分方法 | EO | IR |
|---|---:|---:|
| 依估計單片尺寸均勻切格 | **0.6936** | 0.7447 |
| 梯度峰切分 | 0.4659 | **0.8037** |

EO 的面板有明顯的白色電池格線，梯度峰會切在格線上；IR 的面板平滑，
唯一的強邊緣就是模組外框。`fit_segmenter()` 把方法選擇本身也做成擬合參數。

**兩條跨模態捷徑**（都只吃管線自己的預測，不吃 GT）：

1. **切分的尺寸錨點**——EO 的單片尺寸估計在「整張圖只有一個連通區」時會退化
   （200 張裡有 40 張，佔 32.7% 的 GT 實例、recall≈0）。
   IR 拍的是同一個場景，它切出來的片數是外部錨點（IR 偵測數 vs EO GT 數相關 **0.970**）。
   ⚠️ 只在 EO 自己明顯失敗時才借用——無條件套用會把本來正確的影像弄壞。
2. **根因的語意群**——EO 的 crack 預測決定 IR 該寫哪一群的理由。

## 設計原則

### 官方的尺還沒公布，所以只採納「在整族協定下都贏」的改動

競賽規則寫「各類別之計分與整合方式以主辦單位公布之官方評測程式為準」，
而測試集 2026-09-30 才開放。實測顯示 **macro 與 micro 的分數差 3 倍**
（同一份預測：0.331 vs 0.986）。在這種不確定下用單一協定選方法等於擲硬幣。

`pvvlm.scoring.PROTOCOL_FAMILY` 把所有不確定的自由度做成六把尺
（IoU 門檻、類別整合、影像整合、TIoU vs 二值 IoU），
`scripts/evaluate.py` 一次全量，gate 要求**至少 5/6 把尺不變差**。

### 定位分重建成 Tightness-aware IoU

「TIoU」最可能是 [Liu et al., CVPR 2019](https://arxiv.org/abs/1904.00813)
的 Tightness-aware IoU，因為它正好對應規則寫的
「同時考量漏檢、重複偵測及多餘偵測」：`Ct` 項罰「框沒蓋滿模組」、
`Ot` 項罰「框把隔壁模組也吞進去」。

這在本競賽特別重要——訓練集量到 **10,167 對相鄰模組共邊交疊**，
一般的 `IoU > 0.5` 二值 F1 對「框大一點點」完全不敏感。
實作逐行對照官方 `TIoU-metric/script.py`，⚠️ 但仍是**重建**，不是官方程式。

### 驗證以 index 為單位切，EO 與 IR 一起走

同一個 index 的 EO 與 IR 是**同一個場景**（panel 數相關係數 0.980）。
分開切會讓答案從另一個感測器洩漏過去。

### 跨模態規則只能吃自己的預測

`Pipeline.predict_pair` 先預測 EO、再把**自己預測的** crack 結果餵給 IR。
用 GT 量出來的增益在測試集上不存在。

### gate 換尺時強制作廢舊基準

`GATE_VERSION` 一變，`auto_loop` 就把 `production` 作廢並重量。
文件擋不住「拿新尺的分數比舊尺的基準」這種錯，機制可以。

## 快速開始

```bash
# 0. 安裝
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pip install opencv-python-headless

# 1. 解壓官方訓練集到 train_set/

# 2. 定位分的地板與上界（整族協定）
.venv/bin/python scripts/run_baselines.py --limit 150

# 3. 根因文字分的階梯（真 BERTScore）
.venv/bin/python scripts/text_ladder.py --folds 4 --scorer bert

# 4. 自駕實驗迴圈
.venv/bin/python scripts/auto_loop.py --calibrate classic_floor --calibrate-runs 6  # 先校準 FLOOR
.venv/bin/python scripts/auto_loop.py --queue-file cache/queue.txt --folds 4
.venv/bin/python scripts/auto_loop.py --status
.venv/bin/python -m pvvlm.experiment_log rank        # 增益 / 機器小時

# 4b. 用真 BERTScore 量絕對分數（gate 平常跑毫秒級的代理指標）
.venv/bin/python scripts/measure_bert.py --variant xseg_clf_L3

# 5. 產生提交檔（含官方格式驗證）
.venv/bin/python scripts/predict.py --check
.venv/bin/python scripts/predict.py --test-dir test_set --out submission.json

# 測試
.venv/bin/python -m pytest tests/ -q
```

## 程式庫結構

```
src/pvvlm/
├── geometry.py        多邊形面積、凸多邊形交集、IoU（零相依，有測試）
├── scoring.py         TIoU 重建 + 協定族 + F1 = 0.7·TIoU + 0.3·TEXT
├── dataset.py         labelme 讀取、EO/IR 配對、image-disjoint 切分
├── detect_classic.py  零訓練古典 CV 定位器（分數地板）
├── reasons.py         根因模板庫、語意分群、跨模態規則
├── text_score.py      BERTScore（批次配對矩陣）＋ char/bigram 代理指標
├── classify.py        逐模組異常分類（18 維特徵：絕對 + 與同圖中位數的比值）
├── train_classifier.py 分類器訓練流程（只吃訓練折）
├── refine.py          學習式四角精修（小 CNN；含多 seed 集成）
├── crop_clf.py        crop CNN 分類器 + 與 GBDT 的機率集成
├── pipeline.py        端到端管線（切分 / 分類 / 文字 三段可替換）
├── variants.py        管線變體登錄表 = 自駕迴圈的工作佇列
└── experiment_log.py  實驗 CSV（含機器時間）＋ GATE_VERSION

scripts/
├── run_baselines.py   定位分地板 vs oracle 上界
├── text_ladder.py     根因文字分的分數階梯
├── evaluate.py        gate：整族協定下的端到端分數
├── measure_bert.py    用真 BERTScore 量絕對分數
├── ceiling.py         把損失拆成「切分的錯」與「分類的錯」
├── make_mock_testset.py 用訓練集切片做出形狀像測試集的目錄
├── collect_references.py 把文件裡引用過的論文／repo 整理成索引
├── auto_loop.py       自駕迴圈：跑 → gate → 記錄 → commit
└── predict.py         提交檔產生 + 官方格式驗證
```

## 授權與致謝

- TIoU 指標重建參考 [Yuliang-Liu/TIoU-metric](https://github.com/Yuliang-Liu/TIoU-metric)（CVPR 2019）
- 研究流程依 [NVIDIA/nvidia-kaggle](https://github.com/NVIDIA/nvidia-kaggle) 的 `nvidia-kaggle-skill`（MIT）
