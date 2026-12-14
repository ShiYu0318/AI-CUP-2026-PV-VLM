# 重現指南

這個資料夾裡的東西，是為了讓本競賽的**每一個數字**——每一份提交檔、每一個交叉驗證分數——
都能在另一台機器上重新產生出來（論文／報告用）。

## 一、重建環境

```bash
python3.13 -m venv .venv-repro            # ⚠️ 不要加 --system-site-packages
PIP_USER=0 .venv-repro/bin/pip install -r repro/requirements.txt
PIP_USER=0 .venv-repro/bin/pip install -e . --no-deps
.venv-repro/bin/python -m pytest -q       # 應全數通過
```

| 檔案 | 內容 |
|---|---|
| `requirements.txt` | 程式碼實際 import 的套件，版本釘死（以 AST 掃描原始碼得出） |
| `requirements.lock.txt` | 上面那份裝完之後 `pip freeze` 的完整結果（含傳遞相依） |
| `python.txt` | Python 版本與平台 |
| `models.tsv` | 預訓練模型的 HuggingFace 快照雜湊（BERTScore 用的 `bert-base-chinese`） |

⚠️ **為什麼不能直接用 `pip freeze` 的結果**：比賽前期的 `.venv` 開了
`--system-site-packages`，所有核心套件其實來自全機共用的 `~/Library/Python/3.13`，
freeze 會混進其他專案留下的套件（例如同時有 `opencv-python` 4.13 與 `opencv-python-headless` 5.0）。
`.venv-repro` 是隔離的；與舊環境的數字等價性見 `docs/RESULTS.md §15.7`。

⚠️ **執行緒數是重現條件的一部分。** `src/pvvlm/repro.py` 把 OMP / BLAS / torch / OpenCV
固定為 4 執行緒；放任不管時，同一個變體、同一組 seed 在兩個行程的分數會差 ~0.001
（機器負載改變歸約順序，`docs/RESULTS.md §14.26`）。

## 二、驗證資料

```bash
.venv-repro/bin/python - <<'EOF'
import hashlib, json, os
m = json.load(open("repro/data_manifest.json"))
bad = [p for p, h in m["files"].items()
       if hashlib.sha256(open(os.path.join("data", p), "rb").read()).hexdigest() != h]
print("資料一致 ✓" if not bad else f"有 {len(bad)} 個檔案不同，例如 {bad[:3]}")
EOF
```

`data_manifest.json` 記錄 `data/` 底下每一個檔案的 sha256（訓練標註、訓練影像、測試影像、
官方工具），整體指紋 `ddd365b19dac7326`。資料本身不進 repo。

## 三、重產一份提交檔

每份提交都登記在 `docs/submissions.csv`（給人看的版本是 `docs/SUBMISSIONS.md`），
記有：變體、**產生時的 commit**、工作區是否乾淨、資料指紋、環境、檔案 sha256。

```bash
git checkout <該列的 git_commit>
# variant 為 pipeline 的（scripts/run_pipeline.py 產生）：照該列備註裡的配方或權重
.venv-repro/bin/python scripts/run_pipeline.py --recipe repro/recipes/<配方>.json --out /tmp/re.json
# 其餘舊變體（scripts/predict.py 產生）
.venv-repro/bin/python scripts/predict.py --variant <該列的 variant> --out /tmp/re.json
shasum -a 256 /tmp/re.json               # 前 8 碼應與該列的 sha256_8 相同
```

`repro/recipes/s043.json` 重建出的框與 S043 完全相同（成因句的差異見該檔的說明）。
YOLO 權重放在 `cache/weights/`（不在 repo），配方記有每個權重 sha256 的前 12 碼，執行時會核對。
每個權重的 sha256 與來源記在 `models.tsv`；訓練參數（Ultralytics 的 args.yaml，含起點權重、資料、epoch、seed）在 `train_args/`。
⚠️ MPS 上的訓練不是逐位元可重現，**最終提交用到的權重檔本身必須保存**，不能只靠重新訓練。

每份提交產生時的 commit 記在 `docs/submissions.csv` 的 `git_commit` 欄（工作區是否乾淨記在 `git_dirty`）；`git checkout <該 commit>` 即可。

⚠️ 2026-09-29 作者名稱改寫過一次全部 commit 雜湊；`docs/RESULTS.md` 與 `docs/submissions.csv` 裡早於這天的雜湊在目前的歷史中查不到，
請改用同一天、同一個 commit 訊息對應的 commit（內容不變）。

## 四、重跑交叉驗證分數

```bash
.venv-repro/bin/python scripts/official_cv.py make --fold 0 --split scene
bash scripts/official_cv.sh 0 cache/weights/<權重>.pt sc   # YOLO 推論（第一輪＋依模組大小自動放大）
.venv-repro/bin/python scripts/official_cv.py score --fold 0 --split scene --variant orig
```

評分是官方 kit 第 5～7 節的逐條實作（`src/pvvlm/official_score.py`）；後處理與正式提交同一份
（`src/pvvlm/postprocess.py`）。⚠️ **切法是尺的一部分**：`--split official` 是官方的 12 組，
`--split scene` 是細分場景分組（近乎重複影格的相似度門檻 0.90）。

kit 發布前的舊評估（`scripts/evaluate.py`、自行重建的評分 `scoring.py`）與古典管線已移除，
需要重現舊數字時：`git checkout classic-archive`。

## 五、本機紀錄（不在 repo 裡）

`cache/` 的結構（全部可由程式與官方資料重新產生，**權重例外**——MPS 訓練不是逐位元可重現，以 `models.tsv` 的 sha256 核對）：

| 資料夾 | 內容 | 由誰產生 |
|---|---|---|
| `weights/` | 所有模型權重（YOLO 分割、分類、預訓練） | 訓練完複製進來 |
| `yolo_runs/` | 每次訓練的紀錄：參數、每個 epoch 的分數、曲線圖、中途權重 | `yolo_train.py`、`module_cls.py train` |
| `yolo/` | YOLO 訓練資料集（標註轉換、合成、色盤增強） | `yolo_data.py`、`synth_anomaly.py` |
| `pipeline/` | 測試集預測快取（依權重雜湊）、DINOv2 步驟輸出 | `run_pipeline.py` |
| `ocv/`、`zoomval/` | 離線驗證：官方分組／場景折的影像、標註與預測；縮小版驗證集 | `official_cv.py`、`zoomval.py` |
| `modcls/`、`modfeat/` | 兩階段管線：模組小圖資料集、DINOv2 模組特徵 | `module_crops.py`、`module_cls.py` |
| `viewer/` | 本機資料集瀏覽頁 | `build_viewer.py` |
| `bl/` | 官方 baseline 偵測器在測試集上的輸出 | `baseline_dets.py` |
| `scene/` | 場景分組用的縮圖快取 | `pvvlm.scene` |
| `text/` | 成因群與參考句（`reason_groups.json`） | `reason_groups.py` |
| `logs/` | 訓練與長時間執行的 log | 手動導向 |
| `archive/` | 早期的實驗總表與影像清單，只為追溯 | — |


`cache/`（gate 狀態、各變體的評測結果、權重）只留在本機。實驗帳本與提交紀錄已在比賽結束後公開於 `docs/`。

## 官方 evaluation kit 與資料集補充檔（2026-10-12 發布）

兩者與訓練集、測試集都從[競賽頁的上傳／下載區](https://www.aidea-web.tw/topic/3c8ec48b-0dff-4b14-9b5e-d91bbb98c699?focus=upload)取得。

| 放置位置 | 內容 |
|---|---|
| `data/evaluation_kit/` | `test_images.csv`、`make_submission.py`、`README.md`（正式評分公式）、`sample_submission.json` |
| `data/SolarDefectDataset_supplement/` | 資料集說明、`train_groups.csv`（訓練影格的場景分組） |

`scripts/predict.py` 會優先使用 kit 的 `test_images.csv` 與 `make_submission.py`（可用 `PVVLM_KIT_DIR` 改位置）。
kit 的 `test_images.csv` 與先前從資料夾推得的 `cache/test_images.inferred.csv` 內容與順序完全相同，只差換行字元。
