"""Synthetic experiment with a NON-uniform version distribution P (14 Dec 2026).

Versions are d = 20 binary irrelevant attributes. P is a product distribution (attribute j is 1 with probability q_j)
or a mixture of two product distributions (attributes correlated). Each query draws v ~ P i.i.d.
Same true scores mu and the same unstable set as synth.py (same seeds). An unstable candidate i has a "+" pattern A_i
(1-3 attributes with target values) and, with probability 1/2, a disjoint "-" pattern B_i:
    f_i(v) = o_i + eps * (1[v matches A_i] - 1[v matches B_i]).
Pr_P[match] is computed exactly, and o_i is set so that E_{v~P}[f_i(v)] equals the drawn true score mu_i exactly.
"""
import os, sys, time, subprocess, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "iid")); sys.path.insert(0, os.path.dirname(HERE))
from synth import instance
from synth_iid import formulas_iid
EXE = os.path.join(HERE, "unitopk_attr")

def make_P(kind, d, rng):
    """Return list of (weight, q vector). kind: 'h<spread>' product with q_j ~ U(0.5-h, 0.5+h), or 'mix'."""
    if kind == "mix":
        return [(0.5, rng.uniform(0.05, 0.35, d)), (0.5, rng.uniform(0.65, 0.95, d))]
    h = float(kind[1:]); return [(1.0, rng.uniform(0.5 - h, 0.5 + h, d) if h > 0 else np.full(d, 0.5))]

def pmatch(pat, q):
    return float(np.prod([q[a] if b else 1 - q[a] for a, b in pat])) if pat else 0.0

def run(P="h0.45", n=500, k=10, gap=0.1, s=100, eps=5.0, dl=0.01, d=20, seed=0, R=100.0, grid=False):
    mu, sw, _, _ = instance(n, k, gap, s, eps, d, seed, R, grid)        # same true scores / unstable set as before
    rng = np.random.default_rng(10_000 + seed); comps = make_P(P, d, rng)
    lines = []; pchg = []
    for i in range(n):
        A = B = []
        if sw[i]:
            attrs = rng.permutation(d); ra = int(rng.integers(1, 4)); A = [(int(a), int(rng.integers(0, 2))) for a in attrs[:ra]]
            if rng.random() < 0.5:
                rb = int(rng.integers(1, 4)); B = [(int(a), int(rng.integers(0, 2))) for a in attrs[ra:ra + rb]]
        pp = sum(wc * pmatch(A, q) * (1 - pmatch(B, q)) for wc, q in comps)
        pm = sum(wc * pmatch(B, q) * (1 - pmatch(A, q)) for wc, q in comps)
        o = mu[i] - eps * (pp - pm); pchg.append(pp + pm)
        pat = lambda Z: f"{len(Z)} " + " ".join(f"{a} {b}" for a, b in Z)
        lines.append(f"{o:.12f} {pat(A)} {pat(B)}")
    head = f"{n} {k} {d} {eps} {dl} {max(s,1)} {seed*7919+13} {len(comps)}\n"
    head += "".join(f"{wc} " + " ".join(f"{v:.12f}" for v in q) + "\n" for wc, q in comps)
    t = time.time(); out = subprocess.run([EXE], input=head + "\n".join(lines) + "\n", capture_output=True, text=True, check=True).stdout.split("\n")
    h = out[0].split(); xs = np.array(list(map(int, out[1].split())))
    Q, distinct = int(h[0]), int(h[1]); K = sorted(map(int, h[2:])); assert xs.sum() == Q
    true = sorted(np.argsort(-mu)[:k].tolist()); Dk, full, short = formulas_iid(mu, sw, k, eps, s, dl)
    pch = np.array(pchg)[sw]
    return dict(model="P", P=P, grid=bool(grid), n=n, k=k, gap=gap, s=s, eps=eps, delta=dl, d=d, seed=seed, Q=Q, llm_calls=distinct,
                correct=(K == true), Dk=Dk, full=full, short=short, Q_stable=int(xs[~sw].sum()), Q_swing=int(xs[sw].sum()),
                max_x=int(xs.max()), p_change_min=float(pch.min()) if len(pch) else 0.0, p_change_med=float(np.median(pch)) if len(pch) else 0.0,
                nM=n * (2**d - 1), sec=round(time.time() - t, 2))

if __name__ == "__main__":
    for P in ["h0", "h0.45", "h0.49", "mix"]:
        print(run(P=P, seed=1))
