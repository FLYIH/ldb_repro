"""Recompute CS / CS_L / CS_D with CLIP ViT-B/16 (columns CS_B, CS_L_B, CS_D_B) for a PIE-Bench results dir.
The LDB paper's CS values (about 31) are on the ViT-B scale (ViT-L/14, the PIE-Bench default we use as primary, gives
about 25-27 on the same images), so these columns are the ones to put next to the paper's numbers.

  CUDA_VISIBLE_DEVICES=0 python scripts/clip_b_metrics.py results/table1_final"""
import os, sys
import pandas as pd
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ldb.metrics import Evaluator
from ldb.pie_bench import PIEBench

d = sys.argv[1]; f = f"{d}/rows.csv"
df = pd.read_csv(f, dtype={"id": str})
for c in ["CS_B", "CS_L_B", "CS_D_B"]:
    if c not in df: df[c] = float("nan")
todo = df.index[df["CS_B"].isna()]
print(f"{len(todo)} rows", flush=True)
if len(todo):
    ev = Evaluator(clip_id="openai/clip-vit-base-patch16"); pie = PIEBench(); cache = {}
    for c, i in enumerate(todo):
        r = df.loc[i]; k = str(r["id"]).zfill(12)
        if k not in cache: cache = {k: pie.item(k)}
        it = cache[k]
        m = ev(it["image"], Image.open(r["img"]), it["mask_eval"], r["src_prompt"], r["tgt_prompt"])
        df.loc[i, ["CS_B", "CS_L_B", "CS_D_B"]] = [m["CS"], m["CS_L"], m["CS_D"]]
        if (c + 1) % 200 == 0: df.to_csv(f, index=False); print(f"{c + 1}/{len(todo)}", flush=True)
df.to_csv(f, index=False)
print(df.groupby("method")[["CS_B", "CS_L_B", "CS_D_B"]].mean().round(3).to_string())
