"""Final Table 1 (PIE-Bench, final split) next to the paper's numbers -> results/table1_report.md / .csv

Rows: BLD, BrushNet (from table1_final), LDB n=8 (paper timing setting), LDB n=18 alpha 0.5, LDB n=18 at the
tune-selected alpha, LDB with per-task-group n (select_adaptive_n.py on the RQ1 pilot).  Every LDB variant is run on
the same 620 final-split items as the baselines.
Scales follow the paper: IR x100, HPS x100, AS raw, LPIPS x100.  CLIP columns: ViT-B/16 (paper scale, *_B) and
ViT-L/14 (PIE-Bench default).  PSNR is not comparable with the paper (its PIE-Bench values, 172-185, are not
standard PSNR in dB)."""
import json, os
import pandas as pd

R = "results"
PAPER = {  # paper Table 1, PIE-Bench block (4_experiments.tex)
    "BrushNet": dict(IR=72.77, HPS=26.66, AS=6.17, LPIPS=8.67, CS=31.50, CS_L=22.80, CS_D=16.88, sec=7.51),
    "BLD": dict(IR=50.68, HPS=26.36, AS=6.11, LPIPS=4.19, CS=31.35, CS_L=22.78, CS_D=17.22, sec=1.47),
    "LDB": dict(IR=86.02, HPS=26.60, AS=6.51, LPIPS=1.91, CS=31.66, CS_L=22.76, CS_D=16.74, sec=0.25),
}


def load(d, method):
    f = f"{R}/{d}/rows.csv"
    if not os.path.exists(f): return None
    df = pd.read_csv(f, dtype={"id": str}); df = df[df.method == method]
    for c in ["success_vlm", "success_strict"]:
        if c in df: df[c] = df[c].astype(str).str.lower().eq("true").astype(float)
    return df


sel = json.load(open(f"{R}/tune_n18/alpha.json"))["alpha"] if os.path.exists(f"{R}/tune_n18/alpha.json") else None
variants = [("BLD", "table1_final", "bld"), ("BrushNet", "table1_final", "brushnet"),
            ("LDB n=8, α=0.5（論文計時設定）", "table1_final", "ldb"),
            ("LDB n=18, α=0.5", "table1_final_n18", "ldb"),
            (f"LDB n=18, α={sel}（tune 選出）", "table1_final_n18sel", "ldb"),
            ("LDB 依任務選 n（RQ1 pilot 選出）", "table1_final_adapt", "ldb")]
cols = [("IR", 100), ("HPS", 100), ("AS", 1), ("LPIPS_bg", 1), ("PSNR_bg", 1), ("CS_B", 1), ("CS_L_B", 1), ("CS_D_B", 1),
        ("CS", 1), ("CS_L", 1), ("CS_D", 1), ("success_vlm", 1), ("success_strict", 1), ("sec", 1)]
rows = []
for name, d, m in variants:
    df = load(d, m)
    if df is None or not len(df): continue
    r = {"方法": name, "N": len(df)}
    for c, s in cols:
        r[c] = round(df[c].mean() * s, 3) if c in df and df[c].notna().any() else None
    rows.append(r)
ours = pd.DataFrame(rows)
paper = pd.DataFrame([{"方法": f"論文 {k}", **v} for k, v in PAPER.items()])
ours.to_csv(f"{R}/table1_report.csv", index=False)
an = json.load(open(f"{R}/adaptive_n.json"))["map"] if os.path.exists(f"{R}/adaptive_n.json") else {}
md = ["# Table 1（PIE-Bench final split，620 張）", "",
      "IR、HPS ×100；AS 原始值；LPIPS ×100（背景）；CS_B／CS_L_B／CS_D_B 用 CLIP ViT-B/16（和論文同尺度）；"
      "CS／CS_L／CS_D 用 ViT-L/14（PIE-Bench 預設）；success = VLM 判斷（strict 見 IMPLEMENTATION_NOTES.md）；sec = 每次編輯秒數。",
      "", "## 我們的結果", "", ours.to_markdown(index=False), "",
      "## 論文 Table 1（PIE-Bench）", "", paper.rename(columns={"LPIPS": "LPIPS_bg"}).to_markdown(index=False), "",
      "論文 PSNR（172–185）不是標準 dB 值，不列入比較。論文沒有 success 指標。", ""]
if an:
    md += ["## 依任務選 n 的設定", "", "| 群組 | n | α | pilot 成功率 | 題數 |", "|---|---|---|---|---|"]
    md += [f"| {g} | {v['n']} | {v['alpha']} | {v['success']} | {v['items']} |" for g, v in an.items()]
open(f"{R}/table1_report.md", "w").write("\n".join(md) + "\n")
print("\n".join(md))
