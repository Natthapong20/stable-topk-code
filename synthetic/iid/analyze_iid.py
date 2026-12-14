import json, numpy as np, collections
R = json.load(open("results_iid.json"))
O = json.load(open("../results.json")) + json.load(open("../results_grid.json")) + json.load(open("../results_nprop.json"))
def key(r): return (r["param"], r["n"], r["s"], r["eps"], r["gap"], r["delta"], bool(r.get("grid", False)), r["seed"])
old = {key(r): r for r in O}
print("runs", len(R), "wrong", sum(not r["correct"] for r in R), "above full bound", sum(r["Q"] > r["full"] for r in R))
uniq = {}
for r in R:
    base = r["param"] in ("s","eps","gap","dl") and r["s"]==100 and r["eps"]==5 and r["gap"]==0.1 and r["delta"]==0.01
    uniq[("base" if base else r["param"], r["n"], r["s"], r["eps"], r["gap"], r["delta"], r["grid"], r["seed"])] = r
print("unique runs", len(uniq), "wrong", sum(not r["correct"] for r in uniq.values()), "above", sum(r["Q"] > r["full"] for r in uniq.values()))
P = {"s":"s","eps":"eps","gap_grid":"gap","gap":"gap","n_prop":"n","n":"n","dl":"delta"}
print("\nparam value | mean Q iid | mean Q old(w/o repl.) | iid/old | median iid | mean bound iid | bound/Q | min bound/Q | max_x max")
slopes = {}
for p, kf in P.items():
    xs = sorted({r[kf] for r in R if r["param"] == p}); ys = []
    for v in xs:
        rr = [r for r in R if r["param"] == p and r[kf] == v]
        q = np.array([r["Q"] for r in rr], float); f = np.array([r["full"] for r in rr], float)
        qo = np.array([old[key(r)]["Q"] for r in rr if key(r) in old], float)
        ys.append(q.mean())
        print(f"{p:8s} {v:<6g} | {q.mean():12,.0f} | {qo.mean() if len(qo) else float('nan'):12,.0f} | {q.mean()/qo.mean() if len(qo) else float('nan'):5.2f} | {np.median(q):10,.0f} | {f.mean():14,.0f} | {f.mean()/q.mean():6.1f} | {np.min(f/q):5.2f} | {max(r['max_x'] for r in rr):,}")
    x = np.array(xs, float); y = np.array(ys)
    if p == "dl":
        print("   delta: r(meanQ, log(1/delta)) =", round(np.corrcoef(np.log(1/x), y)[0,1], 4))
    else:
        slopes[p] = np.polyfit(np.log(x), np.log(y), 1)[0]
        extra = ""
        if p == "gap_grid":
            m = x >= 0.1; extra = f"  (0.1-0.2: {np.polyfit(np.log(x[m]), np.log(y[m]), 1)[0]:+.2f})"
        print(f"   slope {slopes[p]:+.2f}{extra}")
a = {r["seed"]: r["Q"] for r in R if r["param"]=="dl" and r["delta"]==0.001}; b = {r["seed"]: r["Q"] for r in R if r["param"]=="dl" and r["delta"]==0.1}
print("paired delta: 0.001 > 0.1 in", sum(a[s] > b[s] for s in a), "of", len(a), "; median ratio", round(float(np.median([a[s]/b[s] for s in a])), 3))
base = [r for r in R if r["param"]=="s" and r["s"]==100]
q = np.array([r["Q"] for r in base], float); f = np.array([r["full"] for r in base], float)
print(f"baseline: mean {q.mean():,.0f} median {np.median(q):,.0f}  = {100*q.mean()/base[0]['nM']:.3f}% of nM; bound/Q mean-ratio {f.mean()/q.mean():.1f}, min per-run {np.min(f/q):.2f}")
allr = list(uniq.values()); print("min bound/Q over all unique runs", round(min(r['full']/r['Q'] for r in allr), 3))
print("runs where some candidate was asked more than M times:", sum(r["max_x"] > r["nM"]//r["n"] for r in allr))
