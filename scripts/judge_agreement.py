"""Agreement between human labels (results/human_labels.csv, from review_server.py) and the automatic judges.
'U' (unsure) labels are dropped; the last label per reviewer and image counts.  -> results/judge_agreement.md

  python scripts/judge_agreement.py"""
import glob, os
import pandas as pd
from sklearn.metrics import cohen_kappa_score

L = pd.read_csv("results/human_labels.csv", dtype=str).drop_duplicates(["reviewer", "exp", "key"], keep="last")
L = L[L.label != "U"]
out = ["# 人工標註 vs 自動判斷", "", "| 實驗 | 審核者 | 盲審 | 判準 | n | 一致率 | Cohen's κ | precision | recall |", "|---|---|---|---|---|---|---|---|---|"]
for (exp, rev), x in L.groupby(["exp", "reviewer"]):
    f = next((g for g in [f"results/{exp}/rows.csv", f"results/{exp}/grid.csv"] if os.path.exists(g)), None)
    if not f: continue
    d = pd.read_csv(f, dtype={"id": str}).drop(columns="id")
    x = x.merge(d, left_on="key", right_on="img")
    y = (x.label == "S").astype(int); blind = f"{(x.blind == '1').mean():.0%}"
    for k, name in [("success", "CLIP margin"), ("success_vlm", "VLM v2"), ("success_strict", "strict")]:
        if k not in x: continue
        p = x[k].astype(str).str.lower().eq("true").astype(int)
        tp, fp, fn = ((p == 1) & (y == 1)).sum(), ((p == 1) & (y == 0)).sum(), ((p == 0) & (y == 1)).sum()
        out.append(f"| {exp} | {rev} | {blind} | {name} | {len(x)} | {(p == y).mean():.2f} | {cohen_kappa_score(y, p):.2f} | "
                   f"{tp / max(tp + fp, 1):.2f} | {tp / max(tp + fn, 1):.2f} |")
open("results/judge_agreement.md", "w").write("\n".join(out) + "\n"); print("\n".join(out))
