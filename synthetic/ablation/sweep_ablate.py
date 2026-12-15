"""No-C ablation: base setting (100 seeds) and the even-spacing gap sweep (5 x 100 seeds).
The full algorithm's results for the same instances are in ../iid/results_iid.json (same code path)."""
import json, sys
from multiprocessing import Pool
from ablate import run
def job(a):
    p, v, sd = a
    r = run("noC", seed=sd) if p == "base" else run("noC", gap=v, grid=True, seed=sd)
    r["param"] = p; return r
if __name__ == "__main__":
    jobs = [("gap_grid", g, sd) for g in [0.02, 0.03, 0.05, 0.1, 0.2] for sd in range(100)] + [("base", None, sd) for sd in range(100)]
    with Pool(2) as pool: res = pool.map(job, jobs, chunksize=1)
    json.dump(res, open("results_noC.json", "w"))
    print(len(res), "runs;", sum(not r["correct"] for r in res), "wrong")
