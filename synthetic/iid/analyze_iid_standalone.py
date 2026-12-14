"""Analysis of the i.i.d. synthetic run that works inside the repository (prints to the screen, writes no files).

Reads results_iid.json from this folder. If the earlier without-replacement run is available as a CSV
(the repository's synthetic/results/results.csv, which has a 'sweep' column), it also prints the old mean
and the ratio i.i.d./old for every point; otherwise those columns are skipped.
Usage (from synthetic/iid):  python analyze_iid_standalone.py [path/to/old/results.csv]
The default old path is ../results/results.csv.
"""
import os, sys, json, csv
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "results_iid.json")))
old_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results", "results.csv")
OLD_NAME = {"delta": "dl", "gap_rand": "gap", "n_fixed": "n"}          # old sweep name -> new param name
def key(param, n, s, eps, gap, delta, grid, seed):
    return (param, int(n), int(s), round(float(eps), 6), round(float(gap), 6), round(float(delta), 6), str(grid) == "True", int(seed))
old = {}
if os.path.exists(old_path):
    for r in csv.DictReader(open(old_path, encoding="utf-8-sig")):
        p = OLD_NAME.get(r["sweep"], r["sweep"])
        old[key(p, r["n"], r["s"], r["eps"], r["gap"], r["delta"], r["grid"], r["seed"])] = int(r["Q"])
    print(f"old without-replacement results: {old_path} ({len(old)} runs)")
else:
    print("old without-replacement results not found; comparison columns skipped")
k = lambda r: key(r["param"], r["n"], r["s"], r["eps"], r["gap"], r["delta"], r["grid"], r["seed"])

print("runs", len(R), "wrong", sum(not r["correct"] for r in R), "above full bound", sum(r["Q"] > r["full"] for r in R))
uniq = {}
for r in R:
    base = r["param"] in ("s", "eps", "gap", "dl") and r["s"] == 100 and r["eps"] == 5 and r["gap"] == 0.1 and r["delta"] == 0.01
    uniq[("base" if base else r["param"],) + k(r)[1:]] = r
print("unique runs", len(uniq), "wrong", sum(not r["correct"] for r in uniq.values()), "above", sum(r["Q"] > r["full"] for r in uniq.values()))

P = {"s": "s", "eps": "eps", "gap_grid": "gap", "gap": "gap", "n_prop": "n", "n": "n", "dl": "delta"}
print("\nparam value | mean Q iid | mean Q old | iid/old | median iid | mean bound | bound/Q | min bound/Q | max_x max")
for p, kf in P.items():
    xs = sorted({r[kf] for r in R if r["param"] == p}); ys = []
    for v in xs:
        rr = [r for r in R if r["param"] == p and r[kf] == v]
        q = np.array([r["Q"] for r in rr], float); f = np.array([r["full"] for r in rr], float)
        qo = np.array([old[k(r)] for r in rr if k(r) in old], float)
        ys.append(q.mean())
        oc = f"{qo.mean():10,.0f} | {q.mean() / qo.mean():5.2f}" if len(qo) == len(rr) else f"{'-':>10} | {'-':>5}"
        print(f"{p:8s} {v:<6g} | {q.mean():10,.0f} | {oc} | {np.median(q):10,.0f} | {f.mean():12,.0f} | {f.mean() / q.mean():6.1f} | {np.min(f / q):5.2f} | {max(r['max_x'] for r in rr):,}")
    x = np.array(xs, float); y = np.array(ys)
    if p == "dl":
        print("   delta: r(meanQ, log(1/delta)) =", round(np.corrcoef(np.log(1 / x), y)[0, 1], 4))
    else:
        extra = ""
        if p == "gap_grid":
            m = x >= 0.1; extra = f"  (0.1-0.2: {np.polyfit(np.log(x[m]), np.log(y[m]), 1)[0]:+.2f})"
        print(f"   slope {np.polyfit(np.log(x), np.log(y), 1)[0]:+.2f}{extra}")
a = {r["seed"]: r["Q"] for r in R if r["param"] == "dl" and r["delta"] == 0.001}
b = {r["seed"]: r["Q"] for r in R if r["param"] == "dl" and r["delta"] == 0.1}
print("paired delta: 0.001 > 0.1 in", sum(a[s] > b[s] for s in a), "of", len(a), "; median ratio", round(float(np.median([a[s] / b[s] for s in a])), 3))
base = [r for r in R if r["param"] == "s" and r["s"] == 100]
q = np.array([r["Q"] for r in base], float); f = np.array([r["full"] for r in base], float)
print(f"baseline: mean {q.mean():,.0f} median {np.median(q):,.0f}  = {100 * q.mean() / base[0]['nM']:.3f}% of nM; bound/Q mean-ratio {f.mean() / q.mean():.1f}, min per-run {np.min(f / q):.2f}")
allr = list(uniq.values())
print("min bound/Q over all unique runs", round(min(r["full"] / r["Q"] for r in allr), 3))
print("runs where some candidate was asked more than M times:", sum(r["max_x"] > r["nM"] // r["n"] for r in allr))
