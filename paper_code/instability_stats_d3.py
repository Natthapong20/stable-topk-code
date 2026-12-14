"""Section III (Instability of LLM scores) and Table I of the paper, computed from the real d = 3 scores.

Input: data_real_d3/d3_main_n300_vary_T.csv (300 resumes x 8 versions, Llama 3.1 8B, temperature 0, fixed seed).
T_mask = 0 is the resume as submitted (base score o_i).
Usage: python instability_stats_d3.py [path/to/d3_main_n300_vary_T.csv]
"""
import os, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "data_real_d3", "d3_main_n300_vary_T.csv")
df = pd.read_csv(path)
assert len(df) == 2400 and df.groupby("base_resume_id").size().eq(8).all()

o = df[df.T_mask == 0].set_index("base_resume_id").score
df["dev"] = df.score - df.base_resume_id.map(o)
g = df.groupby("base_resume_id")
max_dev = g.dev.apply(lambda s: s.abs().max())
mu = g.score.mean()
unstable = max_dev > 0
md = max_dev[unstable]

print(f"resumes {len(max_dev)}, LLM calls {len(df)}")
print(f"unstable {unstable.sum()} of {len(max_dev)} ({100 * unstable.mean():.0f}%)")
print("\nTable I: largest change from the base score over the 8 versions (unstable resumes)")
vc = md.value_counts().sort_index()
print("  largest change (points): " + "  ".join(f"{int(v):>3}" for v in vc.index))
print("  number of resumes:       " + "  ".join(f"{int(c):>3}" for c in vc.values))
print(f"\nmedian largest change: {md.median():g}")
print(f"largest change >= 20: {(md >= 20).sum()} ({100 * (md >= 20).mean():.0f}%)")
print(f"largest change >= 40: {(md >= 40).sum()} ({100 * (md >= 40).mean():.0f}%)")
print(f"largest change <= 5:  {(md <= 5).sum()}")
print(f"epsilon (largest change overall): {md.max():g}")
print(f"median |mean over 8 versions - base score| among unstable: {(mu - o)[unstable].abs().median():.3g}")
top = mu.sort_values(ascending=False)
print(f"\nmean scores: best = {top.iloc[0]:g}, tied at the best value: {(top == top.iloc[0]).sum()}, distinct values: {mu.nunique()}")
print("k in [1, 30] with a strict gap at the cut (Delta > 0):",
      [k for k in range(1, 31) if top.iloc[k - 1] > top.iloc[k]])
