"""Save the synthetic datasets (the worlds the algorithm was tested on) as CSV files.

Each world is rebuilt from its seed with exactly the same code the experiment used (synth.instance),
so these files match results/results.csv run for run.

One row per candidate:
  sweep, value, seed        which run of run_sweeps.py this world belongs to
  cand                      candidate number (0 .. n-1)
  true_score                mu: mean score over all m = 2^d versions
  true_rank                 1 = highest true score
  in_true_topk              1 if the candidate is in the true top-k (the answer the algorithm must find)
  unstable                  1 = score swings (one of the s unstable candidates), 0 = stable
  o                         score of the original version (what you see before asking anything)
  n_versions                m = 2^d versions in total
  n_plus, n_minus           how many versions score o+eps and o-eps; all the others score o
  eps, gap                  settings of this world

The 2^20 ≈ 1 million versions per candidate are not written one by one: the counts above define them fully
(versions are asked in random order at query time).

Usage:
  python3 export_dataset.py                 # example file: baseline world, seed 0
  python3 export_dataset.py --all           # every world used in the experiment, one CSV per sweep (~180 MB total)
  python3 export_dataset.py --sweep s eps   # only some sweeps
"""
import argparse, csv, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from synth import instance
from run_sweeps import jobs

FIELDS = ["sweep", "value", "seed", "cand", "true_score", "true_rank", "in_true_topk", "unstable", "o",
          "n_versions", "n_plus", "n_minus", "eps", "gap"]

def rows_for(name, value, p):
    mu, sw, rows, M = instance(p["n"], p["k"], p["gap"], p["s"], p["eps"], p["d"], p["seed"], 100.0, p["grid"])
    order = np.argsort(-mu); rank = np.empty(len(mu), int); rank[order] = np.arange(1, len(mu) + 1)
    for i, (o, cp, cm) in enumerate(rows):
        yield dict(sweep=name, value=value, seed=p["seed"], cand=i, true_score=f"{mu[i]:.10f}", true_rank=int(rank[i]),
                   in_true_topk=int(rank[i] <= p["k"]), unstable=int(sw[i]), o=f"{o:.10f}", n_versions=M + 1,
                   n_plus=cp, n_minus=cm, eps=p["eps"], gap=p["gap"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--sweep", nargs="*", default=None)
    ap.add_argument("--seeds", type=int, default=100)
    a = ap.parse_args()
    out_dir = os.path.join(HERE, "datasets"); os.makedirs(out_dir, exist_ok=True)

    if not a.all and not a.sweep:
        name, v, p = next(j for j in jobs(a.seeds, ["s"]) if j[1] == 100 and j[2]["seed"] == 0)
        path = os.path.join(out_dir, "example_baseline_seed0.csv")
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows_for("baseline", v, p))
        print("saved", path); return

    only = None if a.all else a.sweep
    files = {}
    for name, v, p in jobs(a.seeds, only):
        if name not in files:
            f = open(os.path.join(out_dir, f"{name}.csv"), "w", newline="")
            files[name] = (f, csv.DictWriter(f, fieldnames=FIELDS)); files[name][1].writeheader()
            print("writing", name, flush=True)
        files[name][1].writerows(rows_for(name, v, p))
    for f, _ in files.values():
        f.close()
    print("saved to", out_dir)

if __name__ == "__main__":
    main()
