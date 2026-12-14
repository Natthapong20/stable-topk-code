"""i.i.d. version of the synthetic experiment. Same instances as synth.py (same seeds, same true scores);
queries draw a version uniformly at random WITH replacement; bound of Theorem 2 without the M cap."""
import os, sys, time, subprocess, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from synth import instance, NC, NH
EXE = os.path.join(HERE, "unitopk_iid")

def formulas_iid(mu, sw, k, eps, s, dl):
    srt = np.sort(mu)[::-1]; Dk = srt[k-1] - srt[k]; th = (srt[k-1] + srt[k]) / 2
    full = 2 * sum(NH(abs(m - th), eps, s, dl) if w else NC(abs(m - th), eps, s, dl) for m, w in zip(mu, sw))
    short = 2 * ((len(mu) - s) * NC(Dk/2, eps, s, dl) + s * NH(Dk/2, eps, s, dl))
    return float(Dk), int(full), int(short)

def run(n=500, k=10, gap=0.1, s=100, eps=5.0, dl=0.01, d=20, seed=0, R=100.0, grid=False):
    mu, sw, rows, M = instance(n, k, gap, s, eps, d, seed, R, grid)
    inp = f"{n} {k} {M} {eps} {dl} {max(s,1)} {seed*7919+13}\n" + "\n".join(f"{o:.12f} {cp} {cm}" for o, cp, cm in rows) + "\n"
    t = time.time(); out = subprocess.run([EXE], input=inp, capture_output=True, text=True, check=True).stdout.split("\n")
    head = out[0].split(); xs = np.array(list(map(int, out[1].split())))
    Q = int(head[0]); K = sorted(map(int, head[1:])); assert xs.sum() == Q
    true = sorted(np.argsort(-mu)[:k].tolist()); Dk, full, short = formulas_iid(mu, sw, k, eps, s, dl)
    return dict(model="iid", grid=bool(grid), n=n, k=k, gap=gap, s=s, eps=eps, delta=dl, d=d, seed=seed, Q=Q, correct=(K == true),
                Dk=Dk, full=full, short=short, Q_stable=int(xs[~sw].sum()), Q_swing=int(xs[sw].sum()),
                max_x=int(xs.max()), asked=int((xs > 0).sum()), nM=n*M, sec=round(time.time() - t, 2))
