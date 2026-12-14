"""Pick a per-task-group (n, alpha) for LDB from a judged RQ1 grid (default: the pilot split, disjoint from final).

Rule (fixed before looking at the final split): for each group, cell success = mean success_strict over the group's
items at (n, alpha).  Keep cells within one item of the best cell (success >= best - 1/items); among them take the
smallest n (faster, better background); then the highest success; then the lower background LPIPS.
'default' (items without an RQ1 group: random edits, add/delete object, background, style) uses the same rule on
all items pooled.

  python scripts/select_adaptive_n.py results/rq1_pilot results/adaptive_n.json"""
import json, sys
import pandas as pd

d, out = sys.argv[1], sys.argv[2]
df = pd.read_csv(f"{d}/rows.csv", dtype={"id": str})
key = next(k for k in ["success_strict", "success_vlm", "success"] if k in df)
df["s"] = df[key].astype(str).str.lower().eq("true").astype(float)


def pick(x):
    g = x.groupby(["n", "alpha"]).agg(s=("s", "mean"), lp=("LPIPS_bg", "mean")).reset_index()
    tol = 1.0 / x["id"].nunique()
    c = g[g.s >= g.s.max() - tol].sort_values(["n", "s", "lp"], ascending=[True, False, True]).iloc[0]
    return dict(n=int(c.n), alpha=float(c.alpha), success=round(float(c.s), 3), best_cell_success=round(float(g.s.max()), 3),
                items=int(x["id"].nunique()))


m = {grp: pick(x) for grp, x in df.groupby("group")}
m["default"] = pick(df)
json.dump(dict(source=d, success_key=key, rule="per group: cells within 1 item of best -> min n -> max success -> min LPIPS_bg",
               map=m), open(out, "w"), indent=1)
print(json.dumps(m, indent=1))
