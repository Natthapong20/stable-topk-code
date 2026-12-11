"""UNI-TOPK: one algorithm for certified / PAC top-k selection of LLM-scored candidates.

Model: candidate i has m versions; version 0 is the base version with known score o_i;
the M = m-1 other versions have unknown scores f_i(v) in [o_i - eps, o_i + eps] (A2).
True score mu_i = (o_i + sum_v f_i(v)) / m.  At most s candidates are not constant (A1).

Per candidate the algorithm queries versions in a uniformly random order WITHOUT replacement.
After x queries (sum S, all-equal flag), the interval for nu_i = mean of the M versions is
  D : [(S + (M-x)(o-eps))/M , (S + (M-x)(o+eps))/M]                  always valid
  C : o +- eps*min(1, ln(1/dx)/x)        if all x answers equal o      (Chernoff-type)
  H : S/x +- eps*sqrt(2 ln(2/dx)/x)      otherwise                     (Hoeffding)
with dx = delta / (s * 2 x (x+1)).  Interval = D intersect (C or H).  delta = 0 -> D only
(= CERT-TOPK).  Stop when min_{K} L >= max_{not K} U - gamma.
"""
import math, random
import numpy as np


class Candidate:
    """Abstract version oracle. value(v) for v in range(M)."""
    def __init__(self, o, M):
        self.o, self.M = o, M


class TableCand(Candidate):
    def __init__(self, o, others):
        super().__init__(o, len(others)); self.others = list(others)
        self.mu = (o + sum(others)) / (len(others) + 1)
    def value(self, v): return self.others[v]


class LazyCand(Candidate):
    """c of the M versions score `alt`, the rest score o.  Which ones: fixed bijection hash."""
    def __init__(self, o, M, c=0, alt=None, rng=None):
        super().__init__(o, M); self.c, self.alt = c, alt
        if c:
            while True:
                a = rng.randrange(1, M)
                if math.gcd(a, M) == 1: break
            self.a, self.b = a, rng.randrange(M)
        self.mu = (o + (M - c) * o + c * (alt if c else 0)) / (M + 1)
    def value(self, v):
        if self.c and (self.a * v + self.b) % self.M < self.c: return self.alt
        return self.o


class Sampler:
    """uniform random order without replacement over range(M), lazily."""
    def __init__(self, M, rng):
        self.M, self.rng = M, rng
        if M <= 5000:
            self.perm = list(range(M)); rng.shuffle(self.perm); self.seen = None
        else:
            self.perm = None; self.seen = set()
    def next(self, x):
        if self.perm is not None: return self.perm[x]
        while True:
            v = self.rng.randrange(self.M)
            if v not in self.seen: self.seen.add(v); return v


def interval(o, M, x, S, alleq, eps, delta, s):
    """interval for mu (not nu)."""
    m = M + 1
    lo = (S + (M - x) * (o - eps)) / M
    hi = (S + (M - x) * (o + eps)) / M
    if delta > 0 and 0 < x < M:
        dx = delta / (s * 2 * x * (x + 1))
        if alleq:
            h = eps * min(1.0, math.log(1 / dx) / x); c = o
        else:
            h = eps * math.sqrt(2 * math.log(2 / dx) / x); c = S / x
        plo, phi = max(lo, c - h), min(hi, c + h)
        if plo <= phi: lo, hi = plo, phi
    return (o + M * lo) / m, (o + M * hi) / m


def uni_topk(cands, k, eps, gamma=0.0, delta=0.0, s=None, rng=None, max_queries=None):
    n = len(cands); s = s or n
    o = np.array([c.o for c in cands], float); M = cands[0].M
    x = np.zeros(n, int); S = np.zeros(n); alleq = np.ones(n, bool)
    samp = [Sampler(M, rng) for _ in range(n)] if delta > 0 or True else None
    L = np.empty(n); U = np.empty(n)
    for i in range(n): L[i], U[i] = interval(o[i], M, 0, 0.0, True, eps, delta, s)
    idx = np.arange(n); Q = 0
    while True:
        order = np.lexsort((idx, -U, -L)); K = order[:k]; R = order[k:]
        ist = K[np.argmin(L[K])]; jst = R[np.argmax(U[R])]
        if L[ist] >= U[jst] - gamma - 1e-12:
            return sorted(K.tolist()), Q
        moved = False
        for t in (jst, ist):
            if x[t] < M and U[t] - L[t] > 1e-12:
                v = samp[t].next(x[t]); val = cands[t].value(v)
                x[t] += 1; S[t] += val; Q += 1; moved = True
                if val != o[t]: alleq[t] = False
                L[t], U[t] = interval(o[t], M, x[t], S[t], alleq[t], eps, delta, s)
        if not moved or (max_queries and Q >= max_queries):
            return sorted(K.tolist()), Q


def gamma_correct(cands, K, gamma):
    mu = np.array([c.mu for c in cands]); m = np.zeros(len(cands), bool); m[K] = True
    return mu[m].min() >= mu[~m].max() - gamma - 1e-9, max(0.0, mu[~m].max() - mu[m].min())
