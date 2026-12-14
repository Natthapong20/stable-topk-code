import json, sys, os
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_attr import run
BASE = dict(n=500, k=10, gap=0.1, s=100, eps=5.0, dl=0.01, d=20)
PS = ["h0", "h0.2", "h0.35", "h0.45", "h0.49", "mix"]
SWEEPS = {"eps": [1.0, 2.5, 5.0, 10.0, 20.0], "s": [25, 50, 100, 200, 400], "dl": [0.1, 0.01, 0.001]}
def job(a):
    p, v, P, seed = a
    if p == "P": r = run(P=v, seed=seed, **BASE)
    elif p == "gap_grid": r = run(P=P, gap=v, grid=True, seed=seed)
    else: kw = dict(BASE); kw[p] = v; r = run(P=P, seed=seed, **kw)
    r["param"] = p; return r
if __name__ == "__main__":
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    out = sys.argv[2] if len(sys.argv) > 2 else "results_P.json"
    jobs = [("P", P, P, sd) for P in PS for sd in range(seeds)]
    for P in ["h0.45", "mix"]:
        jobs += [(p, v, P, sd) for p, vs in SWEEPS.items() for v in vs for sd in range(seeds)]
        jobs += [("gap_grid", g, P, sd) for g in [0.02, 0.03, 0.05, 0.1, 0.2] for sd in range(seeds)]
    jobs.sort(key=lambda j: (j[0] == "gap_grid" and j[1] <= 0.03, j[0] == "eps" and j[1] >= 20), reverse=True)
    with Pool(2) as pool: res = pool.map(job, jobs, chunksize=1)
    json.dump(res, open(out, "w"))
    print(len(res), "runs;", sum(not r["correct"] for r in res), "wrong;", sum(r["Q"] > r["full"] for r in res), "above bound")
