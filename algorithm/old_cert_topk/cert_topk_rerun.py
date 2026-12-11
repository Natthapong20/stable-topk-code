"""Re-run CERT-TOPK on the real d3 scores (300 resumes x 8 variants).
Independent re-implementation from the written spec, used to re-check the 11 Nov numbers.
Usage: python -I cert_topk_rerun.py <d3_main_n300_vary_T.csv>
"""
import csv, sys, math, itertools, collections

def load(path):
    rows = collections.OrderedDict()
    with open(path, encoding='utf-8') as fh:
        for r in csv.DictReader(fh):
            if r.get('valid_output', 'True') not in ('True', 'true', '1'):
                raise ValueError('invalid row')
            rows.setdefault(r['base_resume_id'], {})[int(r['T_mask'])] = int(round(float(r['score'])))
    F = []
    for rid, v in rows.items():
        assert sorted(v) == list(range(8)), rid
        F.append([v[t] for t in range(8)])
    return list(rows), F

def cert_topk(F, k, eps, clip=False, gamma=0.0, trace=False):
    """All bounds kept multiplied by m=8 so arithmetic is exact."""
    n, m = len(F), len(F[0]); M = m - 1
    o = [f[0] for f in F]
    lo = [max(0, x - eps) if clip else x - eps for x in o]
    hi = [min(100, x + eps) if clip else x + eps for x in o]
    q = [0] * n; s = [0] * n; Q = 0; log = []
    while True:
        L = [o[i] + s[i] + (M - q[i]) * lo[i] for i in range(n)]
        U = [o[i] + s[i] + (M - q[i]) * hi[i] for i in range(n)]
        order = sorted(range(n), key=lambda i: (-L[i], -U[i], i))
        K, R = order[:k], order[k:]
        i_w = min(K, key=lambda i: (L[i], K.index(i)))      # weak spot (in K, lowest L)
        j_c = max(R, key=lambda j: (U[j], -R.index(j)))     # challenger (outside K, highest U)
        if trace:
            log.append((Q, i_w, L[i_w] / m, j_c, U[j_c] / m))
        if L[i_w] >= U[j_c] - gamma * m:
            return sorted(K), Q, log
        for x in (j_c, i_w):
            if U[x] > L[x]:
                q[x] += 1; s[x] += F[x][q[x]]; Q += 1

def valid(F, K):
    mu = [sum(f) for f in F]; Ks = set(K)
    a = min(mu[i] for i in Ks); b = max(mu[j] for j in range(len(F)) if j not in Ks)
    return a >= b, max(0, b - a) / len(F[0])

def lb_const(o, k, eps, clip=False, m=8):
    """Theorem: min queries any always-correct deterministic algorithm needs on the
    all-constant instance with these starting scores (box certificate, beta >= 2)."""
    M = m - 1
    def L(x, qq): return m * x - (M - qq) * (min(eps, x) if clip else eps)
    def U(x, qq): return m * x + (M - qq) * (min(eps, 100 - x) if clip else eps)
    best = math.inf
    for t in sorted({L(x, qq) for x in o for qq in range(m)}):
        cost = 0; forced = 0; flex = []
        ok = True
        for x in o:
            a = next((qq for qq in range(m) if L(x, qq) >= t), None)
            b = next((qq for qq in range(m) if U(x, qq) <= t), None)
            if a is None and b is None: ok = False; break
            if b is None: forced += 1; cost += a
            elif a is None: cost += b
            else: cost += b; flex.append(a - b)
        if not ok or forced > k or forced + len(flex) < k: continue
        cost += sum(sorted(flex)[:k - forced])
        best = min(best, cost)
    return best

def sort_by_o(F, k):
    n = len(F); o = [f[0] for f in F]; mu = [sum(f) for f in F]
    cut = sorted(o, reverse=True)[k - 1]
    A = [i for i in range(n) if o[i] > cut]; G = [i for i in range(n) if o[i] == cut]
    rest = [i for i in range(n) if o[i] < cut]; r = k - len(A)
    good = tot = 0
    for S in itertools.combinations(G, r):
        Ss = set(S)
        a = min([mu[i] for i in A] + [mu[i] for i in S])
        b = max([mu[i] for i in rest] + [mu[i] for i in G if i not in Ss])
        good += a >= b; tot += 1
    return good / tot

if __name__ == '__main__':
    ids, F = load(sys.argv[1])
    n = len(F); brute = n * 7
    o = [f[0] for f in F]
    swing = [max(abs(v - f[0]) for v in f) for f in F]
    print(f'loaded {n} resumes x 8 variants; brute force = {brute} queries')
    print(f'swingers = {sum(s > 0 for s in swing)}, max swing = {max(swing)}')
    print()
    print(f"{'k':>3} {'setting':<14} {'A2 broken':>9} {'queries':>8} {'% brute':>8} {'LB(o)':>6} {'correct':>8} {'regret':>7}")
    for k in (5, 10, 20):
        for name, eps, clip, gamma in [('eps=42', 42, False, 0), ('eps=42 + clip', 42, True, 0),
                                       ('eps=25', 25, False, 0), ('eps=25 + clip', 25, True, 0),
                                       ('eps=25, g=5', 25, False, 5)]:
            K, Q, _ = cert_topk(F, k, eps, clip, gamma)
            ok, reg = valid(F, K)
            lb = lb_const(o, k, eps, clip) if gamma == 0 else '-'
            print(f'{k:>3} {name:<14} {sum(s > eps for s in swing):>9} {Q:>8} {100*Q/brute:>7.1f}% {lb:>6} {str(ok):>8} {reg:>7.2f}')
    print()
    for k in (5, 10, 20):
        print(f'sort by starting score, k={k}: P(correct) = {sort_by_o(F, k):.3f}')
