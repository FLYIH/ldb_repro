# Layered Diffusion Brushes 重現（ICCV 2025）

Image and Video Generation 期末專題，國立陽明交通大學，Group 9

重現 Gholami & Xiao, *Layered Diffusion Brushes*（ICCV 2025, arXiv 2405.00313）。

專案分成兩部分：

- **單次編輯：** 核心演算法、baseline（BLD、BrushNet）、評估指標、Table 1 與 RQ1。結果見 [reports/README.md](reports/README.md)。
- **多圖層編輯：** 圖層系統、編輯器 UI、MagicBrush 資料、RQ2 與 RQ3。說明見 [layered/README.md](layered/README.md)，結果見 [reports_layered/README.md](reports_layered/README.md)。

三個研究問題：

- **RQ1：** 不同類型的編輯需要多少去噪步數 n 和筆刷強度 α？
- **RQ2：** 隱藏或修改前面的圖層後，後面的圖層能不能保留？
- **RQ3：** 重用快取的中間狀態，什麼時候能省時間？

---

## 1. 結果

### Table 1 與 RQ1（單次編輯）

**所有數字、圖表、範例圖都在 [reports/README.md](reports/README.md)。** 重點：

| | 成功率（strict） | ImageReward ×100 | 背景 LPIPS ×100 | 秒／次 |
|---|---|---|---|---|
| BLD | 0.68 | 73.9 | 2.06 | 0.67 |
| BrushNet | 0.70 | 82.5 | 3.29 | 0.96 |
| LDB n = 8、α = 0.5（論文設定） | **0.08** | 13.6 | 2.08 | 0.24 |
| LDB n = 18、α = 0.5 | 0.49 | 67.8 | 2.28 | 0.48 |
| *論文 LDB* | – | *86.0* | *1.91* | *0.25* |

- **照論文設定重現不出論文的編輯效果。** 背景保留和速度一致，但 n = 8 時編輯幾乎沒發生。
- **n = 18 時 LDB 才堪用，但仍輸給同 backbone 的 BLD 和 BrushNet。**
- **RQ1：** 成功率主要由 n 決定（n = 23、α = 0.5 時 0.60；n = 8 時最多 0.20）；α 越大、遮罩越大越容易失敗。

### RQ2 與 RQ3（多圖層編輯）

- **RQ2：** 人工抽查 40 組輸出，第二層初次成功 20 組，其中 17 組在修改第一層後仍保留；修改後兩層同時成功的有 14 組。
- **RQ3：** 同一層重試 20 次，沿用快取比每次重新反轉少 42.7% 的時間；重疊時先反轉則幾乎省不到。

完整數字與限制見 [reports_layered/README.md](reports_layered/README.md)。

已知限制（細節見 [docs/IMPLEMENTATION_NOTES.md](docs/IMPLEMENTATION_NOTES.md)）：

- **α 太大或 n 太小會出現彩色碎片（confetti）。**
- **α 很大時遮罩外也會有輕微色偏**（約 3–8/255）。latent 層級的遮罩外是完全不變的，色偏來自 VAE decoder，是方法本身的性質。
- **真實照片經過反轉再重建，背景誤差約 4/255**（DDIM 反轉的固有誤差）。
- **成功判斷靠 VLM（`success_strict`）：** RQ1 上和人工一致（κ 0.82），Table 1 上中等偏高（κ 0.63），會把部分失敗判成成功。

## 2. 安裝

需求：Linux、NVIDIA GPU（≥ 8 GB 即可跑編輯；VLM 判斷器全放 GPU 要約 17 GB，或用 `--max-gpu-gb 9` 部分放 CPU，只要約 10.5 GB）、CUDA 12.x 驅動、conda（Miniconda 即可）。

```bash
git clone https://github.com/VicsonPeng/ldb_repro.git
cd ldb_repro
conda create -p ./.conda python=3.11 -y      # 環境建在 repo 裡的 .conda/（已被 .gitignore 排除）
conda activate ./.conda
pip install -r requirements.txt              # torch 2.6.0（CUDA 12.4 版）+ diffusers 0.32.2 等，版本全部固定
```

- 之後每次開新 terminal 都要先 `cd ldb_repro && conda activate ./.conda`。下面所有指令都假設你在 repo 根目錄、環境已啟用。
- 模型（DreamShaper 7、CLIP、BrushNet、Qwen2.5-VL）第一次用到時會自動下載到 `~/.cache/huggingface`，總共約 25 GB；只用 `LDBEditor` 的話約 2 GB。
- 有多張 GPU 時，用 `export CUDA_VISIBLE_DEVICES=<編號>` 指定要用哪一張。

## 3. 確認環境沒問題

```bash
python -m pytest tests -q -p no:cacheprovider -W ignore
```

應該看到 **31 passed, 1 skipped**（被跳過的是 VLM 測試，GPU 剩不到 10.5 GB 時會自動跳過；10.5–17 GB 時會自動部分放 CPU）。
這 32 項測試把我們的實作逐項對照 diffusers、torchmetrics 和 PIE-Bench 官方程式碼，每項在證明什麼見 [docs/TESTS.md](docs/TESTS.md)。
圖層系統與編輯器的測試另外執行：`python -m pytest layered/tests -q -p no:cacheprovider -W ignore`。

## 4. 跑圖層示範

```bash
python scripts/demo_layers.py
```

流程：生成海灘 → 圖層 1 加船 → 圖層 2 加石頭 → 隱藏圖層 1 → 修改圖層 1（改成紅色漁船）。結果存在 `out/demo_layers/`，終端機會印出每一步的秒數。應該長這樣：

![demo](docs/img/demo_layers.png)

這支腳本是圖層操作的最小範例；完整的圖層系統和編輯器在 [layered/](layered/README.md)。

## 5. 最小用法

```python
import numpy as np
from ldb import LDBEditor, EditParams

ed = LDBEditor()                                         # DreamShaper 7 + DDIM，N = 25 步，512×512，fp16
base = ed.generate("photo of a beach", seed=0)           # 文生圖；真實照片用 ed.invert(pil_image, "描述這張圖的 prompt")

mask = np.zeros((512, 512), np.float32)
mask[250:340, 60:260] = 1                                # 1 = 要編輯的區域，0 = 保持不變

L1 = EditParams(mask=mask, prompt="a white sailing boat on the sea", seed=3, strength=0.75, n=18)
out = ed.edit(base, L1)                                  # 回傳新的 EditState，base 本身不會被改動
out.image.save("boat.png")
print(out.info["sec"], out.info["reinverted"])           # 這次編輯花的秒數；有沒有觸發重新反轉

mask2 = np.zeros((512, 512), np.float32)
mask2[380:500, 330:500] = 1
L2 = EditParams(mask=mask2, prompt="a pile of large rocks on the beach", seed=5, strength=0.5, n=13)
states = ed.apply_layers(base, [L1, L2])                 # 多個圖層依序疊加，回傳每層之後的 state
```

完整的參數表、`info` 計時欄位、圖層語意、隱藏／刪除／修改圖層時該從哪裡重算，全部在 **[docs/API.md](docs/API.md)**。

## 6. 評估與共用設定

評估器的用法：

```python
from ldb.metrics import Evaluator
ev = Evaluator()
m = ev(src_img, edit_img, mask, src_prompt, tgt_prompt)
# m 的欄位：CS, CS_L, CS_D, LPIPS_bg（×100）, PSNR_bg, margin, success
```

### 固定設定

| 項目 | 值 |
|---|---|
| Backbone | `Lykon/dreamshaper-7`，fp16，512×512 |
| Scheduler | DDIM，eta = 0，N = 25，CFG = 7.5 |
| 反轉 | DDIM inversion（論文用 Direct Inversion，差異見 IMPLEMENTATION_NOTES.md） |
| Seed | 每個圖層自己的 `seed`；同參數 + 同 seed → 結果完全相同 |
| 指標 | `ldb/metrics.py`（CLIP ViT-L/14、LPIPS squeeze、PSNR） |
| 硬體 | Table 1、RQ1 的計時用 RTX 4090；RQ3 的計時用 RTX 2080 Ti，兩者的秒數不能直接比較 |

## 7. 目錄

```
ldb/
  editor.py            LDBEditor / EditParams / EditState：生成、反轉、快取 Z_r 和 Z_b、筆刷編輯、圖層串接
  baselines.py         BLD（同 backbone）、full_regen（RQ3 的「全部重算」對照）
  brushnet_baseline.py BrushNet（同 backbone，程式碼取自 IOPaint，Apache-2.0，見 brushnet_src/LICENSE）
  metrics.py           CS / CS-L / CS-D / 背景 LPIPS 與 PSNR / CLIP margin
  vlm_judge.py         編輯成功判斷（Qwen2.5-VL-7B）
  pie_bench.py         PIE-Bench 讀取器與固定切分（tune 20 / pilot 60 / final 620）
  datasets.py          資料集入口（pie；toy 只用來測試腳本）
scripts/
  demo_layers.py       圖層示範
  tune_alpha.py        在 tune split 上選 α
  run_table1.py        Table 1，LDB vs BLD vs BrushNet
  run_rq1.py           Experiment I，n × α × 任務類型
  judge_vlm.py         對任何結果 CSV 補上 VLM 判斷
  review_server.py     本機審核網頁：並排看原圖／編輯後、篩選、人工標註（存到 results/human_labels.csv），盲審模式算 κ
  summarize_table1.py  彙整 Table 1
  analyze_rq1.py       RQ1 的表格、熱度圖、統計檢定
  select_adaptive_n.py 在 RQ1 pilot 上依任務群組選 (n, α)
  clip_b_metrics.py    CLIP ViT-B/16 版 CS（和論文同尺度）
  quality_metrics.py   ImageReward、HPS v2、aesthetic（在 .venv_metrics 跑）
  report_table1.py     Table 1 和論文並排
  judge_agreement.py   人工標註 vs 自動判斷（κ）
  run_all.sh, run_final.sh  Table 1 與 RQ1 全部實驗的 GPU 佇列
  make_report.py       把 results/ 收進 reports/
tests/                 32 項測試（docs/TESTS.md）
docs/
  API.md               介面、圖層語意、計時欄位、參數經驗值
  IMPLEMENTATION_NOTES.md  論文沒寫清楚的地方怎麼決定、baseline 和指標的定義、VLM 校準
  TESTS.md             每項測試證明什麼、實測數字
  EXPERIMENTS.md       Table 1 與 RQ1 實驗的執行步驟、設定、實際花費
layered/               圖層系統、編輯器 UI、MagicBrush 讀取器、RQ2／RQ3 的案例、腳本與測試
reports_layered/       RQ2、RQ3 結果：報告、數據 CSV、統計表、圖表
reports/               Table 1、RQ1 結果：數據 CSV、統計表、圖表、範例圖（進 git）
data/                  資料集（不進 git）
out/, results/         原始輸出與全部圖片（不進 git，可重新產生；索引見 reports/README.md）
```
