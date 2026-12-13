# A 組實驗：執行步驟

所有指令都在 repo 根目錄下執行，並先 `conda activate ./.conda`（安裝方式見 README），以下的 `py` 就是 `python`。

## 0. 資料：PIE-Bench（已就緒，取得方式見 data/README.md）

1. 下載方式見 `data/README.md`。官方 Google 表單沒有回覆，我們用的是 HF 上驗證過的鏡像。
2. 放成以下結構：
   ```
   data/PIE-Bench/mapping_file.json
   data/PIE-Bench/annotation_images/<0_random_140/...>/<id>.jpg
   ```
3. 確認讀得到：`py -c "from ldb.pie_bench import PIEBench; d=PIEBench(); print(len(d), {k: len(v) for k, v in d.splits.items()})"`，應該印出 `700 {'tune': 20, 'pilot': 60, 'final': 620}`。

HF 上的 `UB-CVML-Group/PIE_Bench_pp` 雖然有 700 張圖，但大多數遮罩是整張圖，不能拿來做遮罩式編輯，所以不採用。

## 1. 選 α（只用 tune split）：**編輯和 CLIP 已跑完，VLM 判斷還沒跑**

### tune 的結果（2026-12-12，20 筆，指標用 CLIP ViT-L/14）

| n | 最佳 α（看圖） | CS | CS-L | CS-D | 背景 LPIPS | 看圖 |
|---|---|---|---|---|---|---|
| 8 | 沒有 | 25.5 | 21.1 | 3.9 | 1.43 | α ≤ 0.5 幾乎沒改；α ≥ 0.75 變成碎片 |
| 13 | 0.5 | 26.4 | 22.2 | 8.3 | 1.69 | 物件替換開始成功，α ≥ 0.75 有碎片 |
| 18 | 0.5 | 27.4 | 23.4 | 12.4 | 1.86 | 乾淨又有改到，成功最多 |

- **n = 8 改用 eta = 1（隨機 DDIM）也救不回來**，見 `results/eta_check/` 和 IMPLEMENTATION_NOTES 第 2.5 節。
- **和論文比，CS 要用 ViT-B/16 算才同尺度。** 論文的 CS 31.66 是 ViT-B 的尺度；用 B/16 重算，我們 n = 8 是 31.2、n = 18 是 32.7。CS-D（B/16）則是：論文 16.74、我們 n = 8 只有 7.1、n = 18 是 13.3。論文的 n = 8 數字比較像我們 n = 18 的結果。
- **在任何設定下都做不好的類型：** 刪除物件（type 3）、姿勢（type 5）。風格（type 9）的遮罩是整張圖，不是局部編輯。

### 指令

```bash
py scripts/tune_alpha.py --n 8                                                   # 已跑：results/tune
py scripts/tune_alpha.py --n 13 --alphas 0.25,0.5,0.75,1,1.25 --out results/tune_n13   # 已跑
py scripts/tune_alpha.py --n 18 --alphas 0.25,0.5,0.75,1,1.25 --out results/tune_n18   # 已跑
py scripts/judge_vlm.py results/tune_n18/grid.csv               --max-gpu-gb 9   # 7B 判斷器，部分權重放 CPU，約 10.5 GB GPU
py scripts/tune_alpha.py --select --out results/tune_n18        # 待跑：寫入 alpha.json
```

## 2. Table 1 重現

```bash
py scripts/run_table1.py --split pilot --out results/table1_pilot             # LDB n=8（論文設定）/ BLD / BrushNet
py scripts/run_table1.py --split pilot --methods ldb --n 18 --alpha 0.5 --out results/table1_pilot_n18   # LDB 實際有效的設定
py scripts/judge_vlm.py results/table1_pilot/rows.csv
py scripts/summarize_table1.py results/table1_pilot                     # 產生 summary.md
# pilot 看起來合理之後：
py scripts/run_table1.py --split final --out results/table1_final  (之後同樣跑 judge 和 summarize)
```

- **對照論文 Table 1（PIE-Bench 那一列）：** CS 31.66、CS-L 22.76、CS-D 16.74、LPIPS×100 1.91、0.25 秒／次。
- **注意 backbone 不同：** 我們的 BLD 和 BrushNet 用的是 DreamShaper 7，論文的 baseline 用各自的預設模型，所以絕對數字不會一樣。報告重點放在同一個 backbone 下的相對排序。

## 3. Experiment I（RQ1）

```bash
py scripts/run_rq1.py --split pilot --out results/rq1_pilot             # n ∈ {4,8,13,18,23} × α ∈ {0.25,...,1.25}
py scripts/judge_vlm.py results/rq1_pilot/rows.csv
py scripts/analyze_rq1.py results/rq1_pilot                             # report.md + heatmap_success.png
# 之後：--split final --out results/rq1_final
```

**任務分組**（PIE-Bench 的 editing_type_id）：

| 組別 | 類型 |
|---|---|
| attribute | 6 顏色、7 材質、4 內容 |
| object | 1 換物件 |
| structural | 5 姿態 |

**編輯前就能算的描述子：**
- D1 = 1 − cos(CLIP_text(src), CLIP_text(tgt))
- D2 = 遮罩面積比
- D3 = 組別

**分析內容：**
- 每組在各個 n 和 α 下的成功率、CS-L、背景 LPIPS、延遲；
- 每筆的「最小足夠 n」和整張格子的成功比例；
- 這些量和 D1／D2 的 Spearman 相關，以及跨組別的 Kruskal-Wallis 檢定；
- logistic regression：success ~ group + D1 + D2 + n + α，用 cluster-robust 標準誤（以每筆資料分群）。

## 3.5 一鍵排隊執行

```bash
nohup setsid bash scripts/run_all_a.sh > logs/queue.log 2>&1 &
```

這支腳本有兩條佇列，並行執行，各自等到有足夠空閒顯存的 GPU 才開始：
- **編輯佇列**（約 8 GB）：Table 1 pilot → RQ1 pilot → Table 1 final → RQ1 final。
- **判斷佇列**（約 10.5 GB，`--max-gpu-gb 9`：7B 原版 bf16 權重，放不下的層放 CPU 記憶體。驗證：3B 全放 GPU 和部分放 CPU 各判 12 張，分數到小數第 4 位相同；7B 每張約 1.5 秒）：每個編輯工作完成後，跑 VLM 判斷和彙整。

完成的工作會在 `logs/done_*` 留下標記。中斷後重新執行，已完成的部分會自動跳過。LDB 跑兩種設定：n = 8、α = 0.5（論文設定）和 n = 18、α = 0.5。

## 4. 預估時間（單張 RTX 4090）

| 步驟 | 編輯 + CLIP | 7B 判斷 |
|---|---|---|
| tune | 約 3 分鐘 | 約 3 分鐘 |
| Table 1 pilot | 約 5 分鐘 | 約 3 分鐘 |
| Table 1 final | 約 40 分鐘 | 約 30 分鐘 |
| RQ1 pilot（30 筆 × 25 格） | 約 8 分鐘 | 約 15 分鐘 |
| RQ1 final（約 200 筆） | 約 1 小時 | 約 1.5 小時 |

所有腳本都可以中斷後續跑：已完成的列會自動跳過。

## 5. 待補的信度證據

工具：`python scripts/review_server.py`，開 http://localhost:8765，按「盲審」並把「抽樣張數」設 30，選實驗後逐張標。標註存在 `results/human_labels.csv`，頁面上方即時顯示和 VLM／strict 判定的一致率與 Cohen's κ。

從 tune 和 pilot 各抽 30 張編輯結果，由組員盲標「成功／失敗」，報告 VLM 判斷和人工標註的一致率（Cohen's κ）。
