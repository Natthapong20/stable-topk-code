import json, sys, os
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_iid import run
BASE = dict(n=500, k=10, gap=0.1, s=100, eps=5.0, dl=0.01, d=20)
SWEEPS = {"n": [200, 400, 600, 800, 1000], "gap": [0.02, 0.05, 0.1, 0.15, 0.2], "s": [25, 50, 100, 200, 400],
          "eps": [1.0, 2.5, 5.0, 10.0, 20.0], "dl": [0.1, 0.05, 0.02, 0.01, 0.001]}
def job(a):
    p, v, seed = a
    if p == "gap_grid": r = run(gap=v, grid=True, seed=seed)
    elif p == "n_prop": r = run(n=v, s=v // 5, seed=seed)
    else: kw = dict(BASE); kw[p] = v; r = run(seed=seed, **kw)
    r["param"] = p; return r
if __name__ == "__main__":
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    out = sys.argv[2] if len(sys.argv) > 2 else "results_iid.json"
    jobs = [(p, v, sd) for p, vs in SWEEPS.items() for v in vs for sd in range(seeds)]
    jobs += [("gap_grid", g, sd) for g in [0.02, 0.03, 0.05, 0.1, 0.2] for sd in range(seeds)]
    jobs += [("n_prop", n, sd) for n in [200, 400, 600, 800, 1000] for sd in range(3 * seeds)]
    jobs.sort(key=lambda j: (j[0] in ("gap_grid",) and j[1] <= 0.03, j[0] == "gap" and j[1] <= 0.02), reverse=True)  # slow ones first
    with Pool(2) as pool: res = pool.map(job, jobs, chunksize=1)
    json.dump(res, open(out, "w"))
    print(len(res), "runs;", sum(not r["correct"] for r in res), "wrong;", sum(r["Q"] > r["full"] for r in res), "above full bound")
