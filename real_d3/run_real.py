"""Run Algorithm 1 (and the no-C ablation) on the real d = 3 LLM scores (300 resumes x 8 versions, Llama 3.1 8B).
P uniform on the 8 versions; s = 57 and eps = 42 computed from the data; delta = 0.01; k with a strict gap at the cut."""
import os, sys, json, subprocess, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
csv = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "data_real_d3", "d3_main_n300_vary_T.csv")
seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 100
df = pd.read_csv(csv); F = df.pivot(index="base_resume_id", columns="T_mask", values="score").sort_index()[list(range(8))].values.astype(float)
n = len(F); mu = F.mean(axis=1); dev = np.abs(F - F[:, :1]); s = int((dev.max(axis=1) > 0).sum()); eps = float(dev.max())
srt = np.sort(mu)[::-1]; ks = [k for k in range(1, 31) if srt[k - 1] > srt[k]]
print(f"n={n} s={s} eps={eps} k with Delta>0 (k<=30): {ks}")
body = "\n".join(" ".join(f"{v:g}" for v in row) for row in F) + "\n"
res = []
for k in ks:
    true = sorted(np.argsort(-mu, kind="stable")[:k].tolist()); D = srt[k - 1] - srt[k]
    for variant, exe in [("full", "unitopk_real"), ("noC", "unitopk_real_noC")]:
        for sd in range(seeds):
            out = subprocess.run([os.path.join(HERE, exe)], input=f"{n} {k} {eps} 0.01 {s} {sd*7919+13}\n" + body, capture_output=True, text=True, check=True).stdout.split()
            Q, calls = int(out[0]), int(out[1]); K = sorted(map(int, out[2:]))
            res.append(dict(k=k, Delta=float(D), variant=variant, seed=sd, Q=Q, llm_calls=calls, correct=(K == true)))
    for variant in ["full", "noC"]:
        rr = [r for r in res if r["k"] == k and r["variant"] == variant]
        print(f"k={k} Delta={D:.2f} {variant:4s} wrong={sum(not r['correct'] for r in rr)} meanQ={np.mean([r['Q'] for r in rr]):,.0f} "
              f"calls mean={np.mean([r['llm_calls'] for r in rr]):.0f} min={min(r['llm_calls'] for r in rr)} max={max(r['llm_calls'] for r in rr)}", flush=True)
json.dump(res, open(os.path.join(HERE, "results_real.json"), "w"))
