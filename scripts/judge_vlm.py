"""Post-hoc VLM edit-success judging for any results CSV that has img / src_prompt / tgt_prompt columns.
Source image = column src_img if present, else <dir of img>/source.png.

Instruction (selects the v2 prompt, see ldb/vlm_judge.py): column `instruction` if present, else the PIE-Bench
editing_instruction looked up by `id`.  Also adds `dmask` = mean |edit - source| (RGB in [0,1]) inside the PIE-Bench
edit mask, an objective "did the masked region change at all" measure.

Adds p_vlm, success_vlm (= p_vlm >= 0.5), vlm_prompt (v1/v2), dmask, p_art (artifact question) and
  success_strict = success_vlm and p_art < 0.5 and dmask >= 0.1 (dmask condition skipped when there is no mask)
in place; resumable (each column is only computed where it is missing).
Old v1 scores in a CSV are kept as p_vlm_v1 and re-judged.

  CUDA_VISIBLE_DEVICES=0 python scripts/judge_vlm.py results/rq1_pilot/rows.csv [--max-gpu-gb 9]"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ldb.vlm_judge import EditJudge

ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
ap.add_argument("--save-every", type=int, default=50)
ap.add_argument("--max-gpu-gb", type=float, default=None, help="offload the rest of the weights to CPU RAM (same scores, slower)")
ap.add_argument("--pie", default="data/PIE-Bench/mapping_file.json")
a = ap.parse_args()
df = pd.read_csv(a.csv, dtype={"id": str})
pie = json.load(open(a.pie)) if os.path.exists(a.pie) else {}
pid = df["id"].str.zfill(12) if "id" in df else pd.Series([None] * len(df))   # tune grids were written without zero padding

if "p_vlm" in df and "vlm_prompt" not in df:            # scores from the old (v1-only) judge
    df["p_vlm_v1"] = df.pop("p_vlm"); df.pop("success_vlm")
if "p_vlm" not in df: df["p_vlm"] = np.nan
if "vlm_prompt" not in df: df["vlm_prompt"] = ""
if "dmask" not in df: df["dmask"] = np.nan
if "p_art" not in df: df["p_art"] = np.nan
DMASK_TAU = 0.1


def finish():
    df["success_vlm"] = df["p_vlm"] >= 0.5
    df["success_strict"] = df["success_vlm"] & (df["p_art"] < 0.5) & (df["dmask"].isna() | (df["dmask"] >= DMASK_TAU))


def instruction(i):
    if "instruction" in df and isinstance(df.at[i, "instruction"], str) and df.at[i, "instruction"].strip():
        return df.at[i, "instruction"]
    e = pie.get(pid[i]); return e["editing_instruction"] if e else None


def src_path(r):
    return r["src_img"] if "src_img" in df and isinstance(r.get("src_img"), str) else os.path.join(os.path.dirname(r["img"]), "source.png")


todo = df.index[df["p_vlm"].isna() | df["p_art"].isna()]
print(f"{len(todo)} rows to judge", flush=True)
if len(todo):
    from ldb.pie_bench import mask_decode
    J = EditJudge(a.model, max_gpu_gb=a.max_gpu_gb); cache = {}
    for c, i in enumerate(todo):
        r = df.loc[i]; sp = src_path(r)
        if sp not in cache: cache = {sp: Image.open(sp).convert("RGB")}
        src, ed, ins = cache[sp], Image.open(r["img"]).convert("RGB"), instruction(i)
        if pd.isna(r["p_art"]): df.loc[i, "p_art"] = J.artifact(src, ed)
        if (c + 1) % a.save_every == 0: finish(); df.to_csv(a.csv, index=False); print(f"{c + 1}/{len(todo)}", flush=True)
        if not pd.isna(r["p_vlm"]): continue
        df.loc[i, "p_vlm"] = J(src, ed, r["src_prompt"], r["tgt_prompt"], instruction=ins)
        df.loc[i, "vlm_prompt"] = "v2" if ins else "v1"
        e = pie.get(pid[i])
        if e:
            s = np.asarray(src.resize((512, 512)), float) / 255; t = np.asarray(ed.resize((512, 512)), float) / 255
            df.loc[i, "dmask"] = float(np.abs(s - t).mean(-1)[mask_decode(e["mask"]) > 0].mean())
finish(); df.to_csv(a.csv, index=False)
print(df.groupby([c for c in ["method", "alpha", "n"] if c in df])[["success_vlm", "success_strict", "p_art", "dmask"]].mean().round(3).to_string())
