"""Run every sweep of the synthetic experiment and save one row per run to results/results.csv.

Vary one parameter at a time; the others stay at the baseline
(n=500, k=10, gap=0.1, s=100, eps=5, delta=0.01, d=20, scores in 0-100).

Usage:
  python3 run_sweeps.py            # full run: 100 seeds per point (300 for the n sweep)
  python3 run_sweeps.py --quick    # pilot: 3 seeds per point, a few minutes
  python3 run_sweeps.py --only s eps   # run only some sweeps
Runs already in the CSV are skipped, so you can stop and restart at any time.
"""
import argparse, csv, os, sys, time
from multiprocessing import Pool, cpu_count

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from synth import run

BASE = dict(n=500, k=10, gap=0.1, s=100, eps=5.0, dl=0.01, d=20, grid=False)

# name -> (parameter, values, seeds multiplier, extra settings)
SWEEPS = {
    "n_prop":   ("n",   [200, 400, 600, 800, 1000], 3, {"s_frac": 0.2}),   # s = 20% of n
    "n_fixed":  ("n",   [200, 400, 600, 800, 1000], 1, {}),                # s = 100 fixed
    "s":        ("s",   [25, 50, 100, 200, 400], 1, {}),
    "eps":      ("eps", [1.0, 2.5, 5.0, 10.0, 20.0], 1, {}),
    "gap_grid": ("gap", [0.02, 0.03, 0.05, 0.1, 0.2], 1, {"grid": True}),  # every pair exactly gap apart
    "gap_rand": ("gap", [0.02, 0.05, 0.1, 0.15, 0.2], 1, {}),             # every pair at least gap apart
    "delta":    ("dl",  [0.1, 0.05, 0.02, 0.01, 0.001], 1, {}),
}
FIELDS = ["sweep", "value", "grid", "n", "k", "gap", "s", "eps", "delta", "d", "seed", "Q", "correct", "Dk",
          "full", "short", "Q_stable", "Q_swing", "asked", "nM", "near_swingers", "sec"]

def jobs(seeds, only):
    for name, (par, values, mult, extra) in SWEEPS.items():
        if only and name not in only:
            continue
        for v in values:
            p = dict(BASE); p[par] = v
            if "s_frac" in extra:
                p["s"] = int(round(extra["s_frac"] * p["n"]))
            if extra.get("grid"):
                p["grid"] = True
            for seed in range(seeds * mult):
                yield name, v, dict(p, seed=seed)

def work(job):
    name, v, p = job
    r = run(**p)
    return dict(r, sweep=name, value=v)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="3 seeds per point")
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--procs", type=int, default=max(1, cpu_count() - 1))
    a = ap.parse_args()
    seeds = 3 if a.quick else a.seeds
    out = os.path.join(HERE, "results", "results_quick.csv" if a.quick else "results.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    done = set()
    if os.path.exists(out):
        with open(out, newline="") as f:
            for r in csv.DictReader(f):
                done.add((r["sweep"], float(r["value"]), int(r["seed"])))
    todo = [j for j in jobs(seeds, a.only) if (j[0], float(j[1]), j[2]["seed"]) not in done]
    print(f"{len(todo)} runs to do ({len(done)} already in {out}), {a.procs} processes")

    new = not os.path.exists(out)
    t0 = time.time(); wrong = 0
    with open(out, "a", newline="") as f, Pool(a.procs) as pool:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        for i, r in enumerate(pool.imap_unordered(work, todo), 1):
            w.writerow(r); f.flush()
            wrong += (not r["correct"])
            if i % 50 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"  {i}/{len(todo)} done, {el/60:.1f} min, wrong so far: {wrong}", flush=True)
    print(f"finished -> {out}")

if __name__ == "__main__":
    main()
