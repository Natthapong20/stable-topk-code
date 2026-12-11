"""Independent re-run of Table I (real d3 data) from the v2 draft's Algorithm 1 text.
Pure Python (no numpy). Usage: python -I table1_rerun.py <d3_main_n300_vary_T.csv>
"""
import csv, sys, math, random, collections, statistics

def load(path):
    g = collections.OrderedDict()
    with open(path, encoding='utf-8-sig') as fh:
        for r in csv.DictReader(fh):
            assert r['valid_output'] == 'True'
            g.setdefault(r['base_resume_id'], {})[int(r['T_mask'])] = int(r['score'])
    F = []
    for v in g.values():
        assert sorted(v) == list(range(8))
        F.append([v[t] for t in range(8)])
    return F

class Stats:
    tighter = 0     # times C or H strictly narrowed D
    computed = 0

def interval(o, M, x, S, changed, eps, delta, s, st):
    m = M + 1
    lo = (S + (M - x) * (o - eps)) / M
    hi = (S + (M - x) * (o + eps)) / M
    if x >= 1:
        dx = delta / (2 * s * x * (x + 1))
        if not changed:
            c, h = o, eps * min(1.0, math.log(1 / dx) / x)
        else:
            c, h = S / x, eps * math.sqrt(2 * math.log(2 / dx) / x)
        plo, phi = max(lo, c - h), min(hi, c + h)
        st.computed += 1
        if plo <= phi:
            if plo > lo + 1e-12 or phi < hi - 1e-12:
                st.tighter += 1
            lo, hi = plo, phi
    return (o + M * lo) / m, (o + M * hi) / m

def uni_topk(F, k, eps, delta, s, rng, st):
    n = len(F); M = len(F[0]) - 1
    o = [f[0] for f in F]
    pi = []
    for i in range(n):
        p = list(range(1, M + 1)); rng.shuffle(p); pi.append(p)
    x = [0] * n; S = [0] * n; ch = [False] * n
    L = [0.0] * n; U = [0.0] * n
    for i in range(n):
        L[i], U[i] = interval(o[i], M, 0, 0, False, eps, delta, s, st)
    Q = 0
    while True:
        order = sorted(range(n), key=lambda i: (-L[i], -U[i], i))
        K, R = order[:k], order[k:]
        ist = min(K, key=lambda i: L[i])      # first minimum in K order
        jst = max(R, key=lambda j: U[j])      # first maximum in R order
        if L[ist] >= U[jst]:
            return sorted(K), Q
        moved = False
        for y in (ist, jst):
            if x[y] < M:
                a = F[y][pi[y][x[y]]]
                x[y] += 1; S[y] += a; Q += 1; moved = True
                if a != o[y]: ch[y] = True
                L[y], U[y] = interval(o[y], M, x[y], S[y], ch[y], eps, delta, s, st)
        assert moved, 'no query possible but not stopped'

def main():
    F = load(sys.argv[1]); n = len(F); M = 7
    mu = [sum(f) / 8 for f in F]
    s = sum(1 for f in F if any(v != f[0] for v in f))
    eps = max(abs(v - f[0]) for f in F for v in f)
    print(f'n={n} s={s} eps={eps} nM={n*M}')
    srt = sorted(mu, reverse=True)
    for delta in (0.01, 0.05):
        print(f'\n=== delta={delta}: 30 runs (seeds 0..29) ===')
        print('k  Delta  mean   max  %nM   wrong')
        for k in (18, 19, 20, 24, 25):
            true = sorted(sorted(range(n), key=lambda i: -mu[i])[:k])
            st = Stats(); Qs = []; wrong = 0
            for seed in range(30):
                K, Q = uni_topk(F, k, eps, delta, s, random.Random(seed), st)
                Qs.append(Q); wrong += (K != true)
            print(f'{k}  {srt[k-1]-srt[k]:.2f}  {statistics.mean(Qs):.1f}  {max(Qs)}  {100*statistics.mean(Qs)/(n*M):.1f}  {wrong}/30'
                  f'   [C/H tighter than D: {st.tighter} of {st.computed}]')
    print('\n=== distribution check, delta=0.01, 2000 runs per k ===')
    print('k  mean   sd    min  max  | sd of a 30-run mean | 95% range of a 30-run mean')
    for k in (18, 19, 20, 24, 25):
        st = Stats()
        Qs = [uni_topk(F, k, eps, 0.01, s, random.Random(10_000 + r), st)[1] for r in range(2000)]
        m, sd = statistics.mean(Qs), statistics.stdev(Qs); se = sd / math.sqrt(30)
        print(f'{k}  {m:.1f}  {sd:.2f}  {min(Qs)}  {max(Qs)}  | {se:.2f} | {m-1.96*se:.1f}-{m+1.96*se:.1f}  [C/H tighter: {st.tighter}]')

if __name__ == '__main__':
    main()
