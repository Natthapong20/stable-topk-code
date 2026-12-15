"""Synthetic experiment for UNI-TOPK (experiment plan of 4 Dec 2026).

Instance: n true scores in [0, R], every pair at least DELTA apart (sorted uniforms on [0, R-(n-1)DELTA] plus i*DELTA).
s candidates chosen at random are swingers: a fraction p ~ U(0.1, 0.5) of their M versions differ from the base score,
each by +eps or -eps; the rest (and every version of a stable candidate) equal the base score o.
o is set so that the mean over all m = M+1 versions equals the drawn true score exactly.
"""
import math, json, subprocess, sys, time, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = os.path.join(HERE, "unitopk.exe" if os.name == "nt" else "unitopk")

def NC(T, eps, s, dl):
    a = max(1.0, 2*eps/T); c = max(1.0, math.log(2*s/dl)); return math.ceil(2*a*(c + 2*math.log(4*a*c)))
def NH(T, eps, s, dl):
    b = max(1.0, 8*eps**2/T**2); c = max(1.0, math.log(4*s/dl)); return math.ceil(2*b*(c + 2*math.log(4*b*c)))

def instance(n, k, delta_gap, s, eps, d, seed, R=100.0, grid=False):
    rng = np.random.default_rng(seed); M = 2**d - 1; m = M + 1
    slack = R - (n-1)*delta_gap
    assert slack >= 0, "range too small"
    mu = (np.arange(n)*delta_gap + rng.uniform(0, 1)) if grid else (np.sort(rng.uniform(0, slack, n)) + np.arange(n)*delta_gap)
    rng.shuffle(mu)
    sw = np.zeros(n, bool); sw[rng.choice(n, s, replace=False)] = True
    rows = []; mus = []
    for i in range(n):
        if sw[i]:
            p = rng.uniform(0.1, 0.5); c = int(round(p*M)); cp = int(rng.binomial(c, rng.uniform(0, 1))); cm = c - cp
            o = mu[i] - eps*(cp - cm)/m
        else:
            cp = cm = 0; o = mu[i]
        rows.append((o, cp, cm)); mus.append((o*(M - cp - cm + 1) + (o+eps)*cp + (o-eps)*cm)/m)
    return np.array(mus), sw, rows, M

def formulas(mu, sw, k, eps, s, dl, M):
    n = len(mu); srt = np.sort(mu)[::-1]; Dk = srt[k-1] - srt[k]; th = (srt[k-1] + srt[k])/2
    full = 0
    for i in range(n):
        T = abs(mu[i] - th); N = NH(T, eps, s, dl) if sw[i] else NC(T, eps, s, dl)
        full += min(M, N)
    full = min(n*M, 2*full)
    short = min(n*M, 2*((n - s)*min(M, NC(Dk/2, eps, s, dl)) + s*min(M, NH(Dk/2, eps, s, dl))))
    return Dk, full, short

def run(n=500, k=10, gap=0.1, s=100, eps=5.0, dl=0.01, d=20, seed=0, R=100.0, grid=False):
    mu, sw, rows, M = instance(n, k, gap, s, eps, d, seed, R, grid)
    inp = f"{n} {k} {M} {eps} {dl} {max(s,1)} {seed*7919+13}\n" + "\n".join(f"{o:.12f} {cp} {cm}" for o, cp, cm in rows) + "\n"
    t = time.time(); out = subprocess.run([EXE], input=inp, capture_output=True, text=True, check=True).stdout.split("\n")
    head = out[0].split(); xs = np.array(list(map(int, out[1].split())))
    Q = int(head[0]); K = sorted(map(int, head[1:])); assert xs.sum() == Q
    true = sorted(np.argsort(-mu)[:k].tolist()); Dk, full, short = formulas(mu, sw, k, eps, s, dl, M)
    near = int(np.sum(sw & (np.abs(mu - (np.sort(mu)[::-1][k-1] + np.sort(mu)[::-1][k])/2) < eps)))
    return dict(grid=bool(grid), n=n, k=k, gap=gap, s=s, eps=eps, delta=dl, d=d, seed=seed, Q=Q, correct=(K == true), Dk=Dk,
                full=full, short=short, Q_stable=int(xs[~sw].sum()), Q_swing=int(xs[sw].sum()), asked=int((xs>0).sum()), nM=n*M, near_swingers=near, sec=round(time.time()-t, 2))

if __name__ == "__main__":
    print(run(**{a.split("=")[0]: (float(a.split("=")[1]) if "." in a.split("=")[1] else int(a.split("=")[1])) for a in sys.argv[1:]}))
