"""Compare Algorithm 1 with the no-C ablation on the same instances (paired by seed)."""
import json, numpy as np, os
HERE = os.path.dirname(os.path.abspath(__file__))
F = json.load(open(os.path.join(HERE, "..", "iid", "results_iid.json"))); N = json.load(open(os.path.join(HERE, "results_noC.json")))
print("noC runs", len(N), "wrong", sum(not r["correct"] for r in N), "above Thm2 bound of full alg", sum(r["Q"] > r["full"] for r in N))
def full_of(r):
    if r["param"] == "base": c = [f for f in F if f["param"] == "s" and f["s"] == 100 and f["seed"] == r["seed"]]
    else: c = [f for f in F if f["param"] == "gap_grid" and f["gap"] == r["gap"] and f["seed"] == r["seed"]]
    assert len(c) == 1; return c[0]
print(f"{'setting':14}{'full mean':>12}{'noC mean':>14}{'ratio means':>12}{'median paired':>15}{'noC stable %':>14}{'full stable %':>14}")
rows = [("base", None)] + [("gap_grid", g) for g in [0.02, 0.03, 0.05, 0.1, 0.2]]
out = []
for p, g in rows:
    nn = [r for r in N if r["param"] == p and (g is None or r["gap"] == g)]; ff = [full_of(r) for r in nn]
    qn = np.array([r["Q"] for r in nn], float); qf = np.array([r["Q"] for r in ff], float)
    sn = sum(r["Q_stable"] for r in nn) / qn.sum(); sf = sum(r["Q_stable"] for r in ff) / qf.sum()
    lab = "base" if g is None else f"Delta={g}"
    print(f"{lab:14}{qf.mean():>12,.0f}{qn.mean():>14,.0f}{qn.mean()/qf.mean():>12.1f}{np.median(qn/qf):>15.1f}{100*sn:>13.0f}%{100*sf:>13.0f}%")
    out.append(dict(setting=lab, full_mean=qf.mean(), noC_mean=qn.mean(), ratio=qn.mean()/qf.mean(), median_ratio=float(np.median(qn/qf)), runs=len(nn)))
gs = [0.02, 0.03, 0.05, 0.1, 0.2]
for name, key in [("full", None), ("noC", None)]:
    src = F if name == "full" else N
    m = [np.mean([r["Q"] for r in src if r["param"] == "gap_grid" and r["gap"] == g]) for g in gs]
    print(name, "slope in Delta", round(np.polyfit(np.log(gs), np.log(m), 1)[0], 2))
json.dump(out, open(os.path.join(HERE, "ablation_summary.json"), "w"), indent=1)
