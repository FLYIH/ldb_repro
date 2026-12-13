# 實作筆記：論文沒寫清楚的地方，我們怎麼決定

依據：Gholami & Xiao, ICCV 2025（arXiv 2405.00313v2）。論文 PDF 和 LaTeX 原始碼放在 `docs/paper/`（不進 git），以下引用的位置都指原始碼：`sec/3_method.tex`、`sec/4_experiments.tex`、`sec/X_suppl.tex`。論文沒有公開官方程式碼，專案頁的 code 連結寫「coming soon」。

## 1. 照論文實作的部分

| 項目 | 論文 | 我們的實作 |
|---|---|---|
| backbone | 「LDM-based」；user study 用 DreamShaper 7 + DDIM | DreamShaper 7（`Lykon/dreamshaper-7`）+ DDIM，eta = 0，fp16，512×512 |
| 真實圖片反轉 | Direct Inversion（Ju et al.） | DDIM inversion（不加 CFG）。Direct Inversion 的 source branch 本來就是反轉軌跡，所以快取的 Z_r、Z_b 和它相同 |
| 快取位置 | Z_r：r = N − n；Z_b：b = N − 2 | 相同。N = 25 時，n = 8 → r = 17，b = 23 |
| 噪聲注入 | Z′₀ ~ N(0, σ²I)；Z′₀ ← √Var(Z_r)·Z′₀；Z′_r = Z_r + α(Z′₀ ⊙ m) | 相同，σ = 1 |
| blending | 在 i = b 時，Z′_b ← Z′_b ⊙ m + Z_b ⊙ (1 − m) | 相同。用全域步數 b 判斷，在該步的 denoise 之前做 |
| 編輯時的 prompt | DM(Z′_i, P′, i, S′)，作用在整個 latent | 整個 latent 用 P′ 去噪；遮罩外的漂移在 b 步會被 Z_b 蓋回 |
| 圖層疊加 | 第 k 層的快取來自第 k−1 層的輸出；重疊時把前一層輸出重新反轉 | 前一層輸出裡有 Z_r 就直接用；沒有（後一層的 n 較大）就自動重新反轉 |

## 2. 論文沒規定、由我們決定的部分

| 項目 | 決定 | 理由 |
|---|---|---|
| Var(Z_r) 的範圍 | 整個 latent tensor | 論文沒說；整體變異數最簡單、也最穩定 |
| 遮罩怎麼縮到 latent | 用 area 插值縮到 64×64，保留軟邊；可選 `hard_mask` | 論文只說 m ∈ [0, 1] |
| α 的尺度 | 預設 raw α。Eq. 3（α* ∈ [0, 100]）可以用 `strength_mode="eq3"` 開啟 | 附錄原文：「W is the width of Z (W=512)」、σ = 0.25。我們照字面用 **W = 512**（2026-12-12 從 64 改回），遮罩在 64×64 latent 上計數。論文自己把 latent 寬度寫成 512，有矛盾，所以只能照字面 |
| CFG scale | 7.5 | 論文沒寫，用 SD1.5 的慣例 |
| α 怎麼選 | 只在 tune split（20 筆）上選：成功率最高；平手時（差距在 1 筆以內）取背景 LPIPS 最低的 | 對應 proposal 的「tune strength on held-out validation cases」 |

## 2.5 逐句對照論文原文的結果（2026-12-12）

| # | 論文原文 | 我們 | 判斷 |
|---|---|---|---|
| 1 | Backbone：user study 用「Dreamshaper-7 and the DDIM scheduler」（suppl.） | 相同 | 一致 |
| 2 | Algorithm 1 噪聲注入、blending 公式 | 相同（測試逐位元驗證） | 一致 |
| 3 | b = N − 2 | 相同 | 一致 |
| 4 | Eq. 3 的 W = 512 | 原本用 64 | **已修正為 512** |
| 5 | 反轉用 Direct Inversion | DDIM inversion | 可容忍。LDB 只用反轉軌跡上的 Z_r、Z_b，Direct Inversion 的 source branch 就是反轉軌跡；它的修正項是給 prompt-to-prompt 的 attention 注入用的，LDB 用不到 |
| 6 | Algorithm 1 寫 DM(Z′_i, P′, i, **S′**)，把 seed 傳給去噪 | DDIM eta = 0（新增 `eta` 參數可以切換） | 有歧義。**已實測（tune 20 筆，`results/eta_check/`）：** n = 8 改用 eta = 1 時，碎片稍微減少，CS_L 從 20.8 升到 21.9；但貓還是沒變老虎、魚也沒變鯊魚，n = 8 依然改不動。這個假設救不了 n = 8，所以預設維持 eta = 0 |
| 7 | Z′₀ ~ N(0, σ²I) 的 σ 沒有定義 | σ = 1 | 可容忍。σ 只是 α 的整體倍率，我們會在 tune split 上掃 α |
| 8 | CFG scale 沒寫 | 7.5 | 論文沒寫，只能用慣例值 |
| 9 | Table 1 的 LDB 用 n = 8；user study「n = 5」 | n = 8 時在 PIE-Bench 真實圖片上幾乎改不動；n = 13–18 才有效 | **重現差異**，見 EXPERIMENTS_A.md。論文自己的 r ablation 也說 r = 12（n = 13）的 HPS 最好 |
| 10 | PIE-Bench 的 PSNR 是 172–185 | 我們用標準算法，約 40 | 論文的 PSNR 算法不標準，沒辦法照著算，**PSNR 不跟論文比**。LPIPS、CS、CS-L、CS-D 是標準算法，可以比 |
| 11 | 每次編輯 0.25 s（n = 8，RTX 4090） | 0.23 s | 一致 |

## 3. Baseline，全部使用同一個 backbone、DDIM、N = 25

- **BLD：** 從純噪聲開始。每一步之後，遮罩外換成把原圖前向加噪到同一 timestep 的 latent（Avrahami et al. 2023）。程式在 `ldb/baselines.py`。
- **BrushNet：** 用官方 segmentation-mask 權重的 diffusers 版本（`Sanster/brushnet_segmentation_mask`）。pipeline 程式碼取自 IOPaint 1.6.0（Apache-2.0），放在 `ldb/brushnet_src/`。預設不做像素層的背景貼回（論文說用各方法的預設設定）。
- **論文 Table 1 裡的 IP2P、SDI、HD-Painter** 用的是不同的 backbone。我們的 proposal 寫的是「matched backbone」，所以沒有收進來；如果要補，請在報告裡註明 backbone 不同。

## 4. 評估指標（`ldb/metrics.py`）

照 PIE-Bench 官方評估程式的慣例：
- **CS：** 整張圖和目標 prompt 的 CLIP 分數，max(100·cos, 0)，用 CLIP ViT-L/14。
- **CS-L：** 編輯後影像乘上遮罩，再和目標 prompt 算 CLIP 分數。
- **CS-D：** 方向性 CLIP 相似度 ×100，算法是 cos(E_I(edit) − E_I(src), E_T(tgt) − E_T(src))。
- **背景 LPIPS（×100）與 PSNR：** 兩張圖都乘上 (1 − mask) 之後再算。LPIPS 用 squeeze 網路，和 PIE-Bench 相同。評估用的遮罩照官方程式，把影像最外圈 1 px 也標成遮罩。

### 編輯成功（Edit success）

主要判準是 **VLM 判斷**（`ldb/vlm_judge.py`，Qwen2.5-VL-7B-Instruct）：
- 輸入原圖、編輯後的圖、來源 prompt 和目標 prompt。
- 問「是否乾淨地呈現了預期的改變」，用正向和反向兩種問法各問一次，取平均，以抵消 yes-bias。
- p ≥ 0.5 判為成功。

只用 CLIP 判斷會出錯：
- CLIP margin 會把彩色碎片（confetti）也算成成功。
- 在 toy 測試中，碎片的 CLIP margin 是正的，結果被判為成功。

校準（狗 → 貓，n ∈ {8, 13, 18, 23} × α ∈ {0.25, 0.5, 1, 1.5}，對照人工標註）：

| 模型 | 結果 |
|---|---|
| Qwen2.5-VL-3B | 成功 0.50–0.56、失敗 0.34–0.48，分不開，**不採用** |
| Qwen2.5-VL-7B | 16 格中 15 格和人工標註一致。碎片 0.14–0.40；成功 0.52–0.64；原圖對自己 0.46。唯一不一致的是「帶貓紋的狗」（n = 13, α = 0.25），本來就有爭議 |

**2026-12-13 修正：改用編輯指令發問（prompt v2）。** 在 PIE-Bench 上檢查 v1（拿來源 caption 和目標 caption 問）時發現，它會把「沒改」判成成功。原因是 PIE-Bench 的目標 caption 描述整張圖，沒改的圖本來就大致符合。v2 改為把 PIE-Bench 的 `editing_instruction`（例如 "Make the background dark"）給 VLM，並明說「相關部分和原圖一樣就答 No」。沒有指令時（例如 toy 測試）仍用 v1。

tune split 上的對照（7B，門檻 0.5；標註是我們看圖判的，n = 46）：

| 組別 | 張數 | v1 正確 | v2 正確 |
|---|---|---|---|
| n = 18, α 0.5（7 成功、12 失敗，1 張有爭議剔除） | 19 | 0.58 | 0.84 |
| n = 8, α 0.25，看過確定沒改的 | 7 | 0.00 | 0.43 |
| 原圖對自己（一定是失敗） | 20 | 0.60 | 0.95 |
| 合計 | 46 | 0.50 | 0.83 |
| n = 8, α 1.25（碎片，未逐張標）判成功的比例 | 20 | 0.00 | 0.00 |

v2 對「只有一點點改變」的圖仍會誤判。因此另外記錄 `dmask` 欄位：PIE-Bench 遮罩內 |編輯後 − 原圖| 的平均（RGB 值在 0–1）。上面的資料中，判為成功的 7 張 dmask 都 ≥ 0.116，n = 8 沒改的 7 張都 < 0.08，原圖是 0。要不要加「dmask ≥ 0.1 才算成功」的門檻，等人工標註後再決定，不拿這 46 張來定門檻（避免過擬合）。`p_vlm_v1` 欄位保留舊分數供對照。

**待做：** 用 tune 和 pilot split 各抽 30 張做人工標註，報告 VLM 和人工的一致率。這是 G9 等級的信度證據，也要放進期末報告。CLIP margin（`success` 欄位，閾值 1.0）保留為輔助指標。

## 5. 已觀察到的現象（給 RQ1 參考）

- **n = 8 改不動物件：** 在 n = 8（論文 Table 1 的設定）時，「狗 → 貓」「加一艘船」都做不到：α 小時沒變化，α 大時變成碎片。要 n ≥ 18 才能乾淨地完成。屬性類的改動（顏色、材質）則預期 n = 8 就夠。這正是 RQ1 的核心問題。
- **α 的可用區間很窄：** 大約 0.25–1.0，而且上限會隨 n 變化：n 小的時候，上限也比較小。
