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
.venv-repro/bin/python scripts/predict.py --variant <該列的 variant> --out /tmp/re.json
shasum -a 256 /tmp/re.json               # 前 8 碼應與該列的 sha256_8 相同
```

另外每份提交的 commit 打了 git tag：`submission/S001` 之類。

⚠️ 作者改名（2026-09-29）改寫過一次全部 commit 雜湊。`docs/RESULTS.md` 若引用了
舊雜湊，到 `commit_map.tsv` 查對應的新雜湊（內容不變，tree 雜湊相同）。

## 四、重跑交叉驗證分數

```bash
.venv-repro/bin/python scripts/evaluate.py --variant <變體> --folds 4
```

⚠️ **切法是尺的一部分。** 自 `GATE_VERSION = 2026-10-07.scene-grouped-v4` 起，交叉驗證以
**場景分組**（近乎重複影格的相似度門檻 0.90，再分層平衡異常）切折——
舊的依影像編號切法讓一半的驗證影像在訓練折裡有近乎重複的影格，分數被高估
（`docs/RESULTS.md §15.5`）。要重現舊數字請加 `--split index`，並以帳本記載的
`GATE_VERSION` 解讀它們。

## 五、本機紀錄（不在 repo 裡）

`docs/`（實驗帳本、提交紀錄）與 `cache/`（gate 狀態、各變體的評測結果）
依 README 的政策只留在本機，**不另外備份**（2026-10-07 決定）。

## 官方 evaluation kit 與資料集補充檔（2026-10-12 發布）

| 放置位置 | 內容 |
|---|---|
| `data/author-kit_1012/` | `test_images.csv`、`make_submission.py`、`README.md`（正式評分公式）、`sample_submission.json` |
| `data/SolarDefectDataset_supplement/` | 資料集說明、`train_groups.csv`（訓練影格的場景分組） |

`scripts/predict.py` 會優先使用 kit 的 `test_images.csv` 與 `make_submission.py`（可用 `PVVLM_KIT_DIR` 改位置）。
kit 的 `test_images.csv` 與先前從資料夾推得的 `cache/test_images.inferred.csv` 內容與順序完全相同，只差換行字元。

## 官方 Baseline（比較實驗用，2026-10-23 取得）

| 放置位置 | 內容 | 授權 |
|---|---|---|
| `baseline/`（競賽頁下載的官方 Baseline 壓縮檔） | 程式、PRB-FPN 偵測器權重 `prb/runs/train/pv/weights/best.pt`、微調過的 Qwen 根因模型 | `prb/` GPL-3.0；`weights/qwen_reason/` Apache-2.0（衍生自 Qwen2.5-0.5B-Instruct） |

不在 repo 裡（`.gitignore`）。比較實驗的重現步驟：

```bash
python3.13 -m venv .venv-baseline
PIP_USER=0 .venv-baseline/bin/pip install torch torchvision numpy opencv-python pyyaml scipy tqdm pandas seaborn matplotlib einops pillow requests
.venv-baseline/bin/python baseline/tools/ir_gray.py --images data/test_set/IR/image --out cache/bl/IR_lum
cd baseline/prb && ../../.venv-baseline/bin/python detect.py --weights runs/train/pv/weights/best.pt \
    --source <影像資料夾> --img-size 1280 --conf-thres 0.05 --iou-thres 0.45 \
    --save-txt --save-conf --nosave --no-trace --device cpu --project ../../cache/bl/det --name <EO|IR_lum|IR_lut>
.venv-repro/bin/python scripts/baseline_dets.py --labels cache/bl/det/<名稱>/labels --modality <EO|IR> --out cache/bl/<名稱>.json
```

結果與分析：本機 `docs/08-官方Baseline比較.md`、`docs/RESULTS.md` §15.50～§15.52。
