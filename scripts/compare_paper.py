"""Why does LDB fall behind?  Two checks against the paper, written to reports/.

1. The paper's own PIE-Bench outputs (arXiv LaTeX source, docs/paper/src/figures/pie/, 8 items, all in our final split)
   next to ours for LDB n = 8, LDB n = 18 and BLD  -> reports/fig/paper_vs_ours.jpg
2. Edit prompt: full target caption vs only the edited words in [brackets] (the paper's figures label LDB edits
   'pig', 'leopard', ...), pilot split, alpha = 0.5                       -> reports/tables/prompt_phrase_test.md

  python scripts/run_table1.py --split pilot --methods ldb --n 8  --alpha 0.5 --prompt phrase --out results/table1_pilot_phrase_n8
  python scripts/run_table1.py --split pilot --methods ldb --n 18 --alpha 0.5 --prompt phrase --out results/table1_pilot_phrase_n18
  python scripts/judge_vlm.py results/table1_pilot_phrase_n{8,18}/rows.csv --max-gpu-gb 9
  python scripts/compare_paper.py"""
import os, sys
import numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ldb.pie_bench import PIEBench

P = "docs/paper/src/figures/pie"
IDS = ["111000000009", "123000000004", "421000000000", "124000000005", "522000000001", "311000000008", "824000000006", "922000000006"]
os.makedirs("reports/fig", exist_ok=True); os.makedirs("reports/tables", exist_ok=True)
pie = PIEBench(); split = {i: s for s, v in pie.splits.items() for i in v}

F = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12); W = 160
cols = ["PIE source", "paper LDB", "paper BLD", "paper BrushNet", "ours LDB n=8", "ours LDB n=18", "ours BLD"]
sheet = Image.new("RGB", (W * len(cols), 18 + (W + 18) * len(IDS)), "white"); d = ImageDraw.Draw(sheet)
for j, c in enumerate(cols): d.text((j * W + 3, 3), c, fill="black", font=F)
for k, i in enumerate(IDS):
    sp = split[i]
    ims = [pie.item(i)["image"]] + [Image.open(f"{P}/{m}/{i}.jpeg") for m in ["diffusionBrush", "bld", "BrushNet"]] + \
          [Image.open(f"results/table1_{sp}/ldb/{i}.png"), Image.open(f"results/table1_{sp}_n18/ldb/{i}.png"),
           Image.open(f"results/table1_{sp}/bld/{i}.png")]
    y = 18 + k * (W + 18); d.text((3, y + 2), f"{i}  {pie.meta[i]['editing_prompt']}", fill="black", font=F)
    for j, im in enumerate(ims): sheet.paste(im.convert("RGB").resize((W, W)), (j * W, y + 18))
sheet.save("reports/fig/paper_vs_ours.jpg", quality=88)

T = lambda s: s.astype(str).str.lower().eq("true")
base = pd.read_csv("results/table1_pilot/rows.csv", dtype={"id": str})
R = {"LDB n=8, full caption": base[base.method == "ldb"],
     "LDB n=8, edited words only": pd.read_csv("results/table1_pilot_phrase_n8/rows.csv"),
     "LDB n=18, full caption": pd.read_csv("results/table1_pilot_n18/rows.csv"),
     "LDB n=18, edited words only": pd.read_csv("results/table1_pilot_phrase_n18/rows.csv"),
     "BLD (full caption)": base[base.method == "bld"], "BrushNet (full caption)": base[base.method == "brushnet"]}
t = pd.DataFrame([dict(setting=k, N=len(x), success_strict=T(x.success_strict).mean(), success_vlm=T(x.success_vlm).mean(),
                       p_art=x.p_art.mean(), dmask=x.dmask.mean(), CS_D=x.CS_D.mean(), CS_L=x.CS_L.mean(),
                       LPIPS_bg=x.LPIPS_bg.mean()) for k, x in R.items()]).round(3)
open("reports/tables/prompt_phrase_test.md", "w").write(
    "# Edit prompt test (pilot split, 60 items, alpha = 0.5)\n\nEvaluation always uses the full target caption. "
    "dmask = mean |edit - source| inside the mask (0-1).\n\n" + t.to_markdown(index=False) + "\n")
print(t.to_string(index=False))
