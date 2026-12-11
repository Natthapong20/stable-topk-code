#!/usr/bin/env python3
"""CERT-TOPK and the metrics of the 2026-11-06 draft (sections 2-8), re-implemented
from the written spec and run on the REAL d3 file (d3_main_n300_vary_T.csv).

The original script (claude/sim_algorithm_opus_2026-11-06.py) was not available,
so this is an independent re-implementation. Pure Python, no numpy.

All interval end points are kept SCALED BY m (= |T| = 8): for person i with q
queried variants, m*L_i = o_i + sum(queried f) + (m-1-q)*lo_i, where
lo_i = o_i - eps (or max(0, o_i - eps) with clip). With integer scores, integer
eps and gamma a multiple of 1/m, every quantity is an exact integer/float.

Usage:
  python -I cert_topk_d3_real.py --selftest
  python -I cert_topk_d3_real.py --d3 d3_main_n300_vary_T.csv --out results_d3_real
"""
import argparse
import bisect
import collections
import csv
import itertools
import json
import math
import os
import random
import sys
from fractions import Fraction

INF = float('inf')


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def load_d3(path):
    rows = collections.OrderedDict()
    with open(path, encoding='utf-8') as fh:
        for r in csv.DictReader(fh):
            if r.get('valid_output', 'True') not in ('True', 'true', '1'):
                raise ValueError('invalid row %r' % r['base_resume_id'])
            rows.setdefault(r['base_resume_id'], {})[int(r['T_mask'])] = int(round(float(r['score'])))
    ids = list(rows)
    m = 1 + max(max(v) for v in rows.values())
    F = []
    for rid in ids:
        v = rows[rid]
        if sorted(v) != list(range(m)):
            raise ValueError('resume %s does not have all %d variants' % (rid, m))
        F.append([v[t] for t in range(m)])
    return ids, F


def bounds(o, eps, clip):
    if clip:
        return max(0, o - eps), min(100, o + eps)
    return o - eps, o + eps


def true_valid_regret(F, K):
    """valid <=> min_K mu >= max_{not K} mu (ties allowed); regret in score points."""
    m = len(F[0])
    Ks = set(K)
    mu = [sum(f) for f in F]
    a = min(mu[i] for i in Ks)
    b = max(mu[j] for j in range(len(F)) if j not in Ks)
    return a >= b, max(0, b - a) / m


# ----------------------------------------------------------------------------
# IN / OUT / AMBIG
# ----------------------------------------------------------------------------
def labels_box(L, U, k):
    """Lemma 3 (sufficient conditions). Returns list of 'IN'/'OUT'/'AMBIG'."""
    n = len(L)
    Us = sorted(U)
    Ls = sorted(L)
    lab = []
    for i in range(n):
        # #{j != i : U_j >= L_i}; i itself always counts (U_i >= L_i)
        c_in = n - bisect.bisect_left(Us, L[i]) - 1
        # #{j != i : L_j > U_i}; i itself never counts (L_i <= U_i)
        c_out = n - bisect.bisect_right(Ls, U[i])
        if c_in <= k - 1:
            lab.append('IN')
        elif c_out >= k:
            lab.append('OUT')
        else:
            lab.append('AMBIG')
    return lab


def labels_sparse(L, U, o_s, k, beta, D=frozenset()):
    """Lemma 3' (exact conditions with swing quota beta = s - |D|).
    L, U, o_s are all scaled by m (o_s = m*o)."""
    n = len(L)
    lab = []
    for x in range(n):
        # OUT_x
        opts = [(U[x], 0)] if x in D else [(U[x], 1), (o_s[x], 0)]
        best = INF
        for v, c in opts:
            if beta - c < 0:
                continue
            above = 0
            movable = 0
            for i in range(n):
                if i == x:
                    continue
                if L[i] > v:
                    above += 1
                elif i not in D and L[i] <= v < o_s[i]:
                    movable += 1
            best = min(best, above + max(0, movable - (beta - c)))
        is_out = best >= k
        # IN_x
        opts = [(L[x], 0)] if x in D else [(L[x], 1), (o_s[x], 0)]
        worst = -INF
        for v, c in opts:
            if beta - c < 0:
                continue
            atleast = 0
            pay = 0
            for j in range(n):
                if j == x:
                    continue
                if j in D:
                    if U[j] >= v:
                        atleast += 1
                else:
                    if o_s[j] >= v:
                        atleast += 1
                    elif v <= U[j]:
                        pay += 1
            worst = max(worst, atleast + min(beta - c, pay))
        is_in = worst <= k - 1
        lab.append('IN' if is_in else ('OUT' if is_out else 'AMBIG'))
    return lab


def initial_intervals(o, m, eps, clip=False, h0=True):
    """Scaled initial intervals. h0=True: [o - (1-w0) eps, o + (1-w0) eps] (sec 2.3);
    h0=False: the older +-eps band."""
    L, U = [], []
    for x in o:
        lo, hi = bounds(x, eps, clip)
        if h0:
            L.append(x + (m - 1) * lo)
            U.append(x + (m - 1) * hi)
        else:
            L.append(m * lo)
            U.append(m * hi)
    return L, U


def band_b(F, k, eps, clip=False, h0=True):
    m = len(F[0])
    o = [f[0] for f in F]
    L, U = initial_intervals(o, m, eps, clip, h0)
    lab = labels_box(L, U, k)
    return lab.count('AMBIG'), lab


def band_bs(F, k, eps, s, clip=False):
    m = len(F[0])
    o = [f[0] for f in F]
    L, U = initial_intervals(o, m, eps, clip, True)
    lab = labels_sparse(L, U, [m * x for x in o], k, s)
    return lab.count('AMBIG'), lab


# ----------------------------------------------------------------------------
# CERT-TOPK
# ----------------------------------------------------------------------------
def run_cert(F, k, eps, gamma=0.0, clip=False, s=None, rule='pair', rank=None,
             record=False):
    """rule='pair': CERT-TOPK (query i* and j*); rule='wider': ALG-1.
    rank: tie-break permutation (default: file order).
    Ties: K = first k of sort by (-L, -U, rank); i* = first element of K in that
    order with the minimum L (numpy argmin semantics); j* = first element of
    the rest with the maximum U (numpy argmax semantics)."""
    n = len(F)
    m = len(F[0])
    nv = m - 1
    o = [f[0] for f in F]
    lo, hi = [], []
    for x in o:
        a, b = bounds(x, eps, clip)
        lo.append(a)
        hi.append(b)
    if rank is None:
        rank = list(range(n))
    g8 = gamma * m
    nq = [0] * n
    sq = [0] * n
    D = set()
    Q = 0
    rounds = 0
    queried_people = []
    seen = set()
    while True:
        collapsed = s is not None and len(D) >= s
        L = [0] * n
        U = [0] * n
        for i in range(n):
            if collapsed and i not in D:
                L[i] = U[i] = m * o[i]
            else:
                base = o[i] + sq[i]
                u = nv - nq[i]
                L[i] = base + u * lo[i]
                U[i] = base + u * hi[i]
        order = sorted(range(n), key=lambda i: (-L[i], -U[i], rank[i]))
        K = order[:k]
        R = order[k:]
        minL = min(L[i] for i in K)
        istar = next(i for i in K if L[i] == minL)
        maxU = max(U[j] for j in R)
        jstar = next(j for j in R if U[j] == maxU)
        if L[istar] >= U[jstar] - g8:
            break
        if rule == 'pair':
            targets = [x for x in (istar, jstar) if U[x] > L[x]]
        elif rule == 'wider':
            wi, wj = U[istar] - L[istar], U[jstar] - L[jstar]
            if wi >= wj:
                targets = [istar] if wi > 0 else [jstar]
            else:
                targets = [jstar]
            targets = [x for x in targets if U[x] > L[x]]
        else:
            raise ValueError(rule)
        if not targets:
            raise RuntimeError('no progress possible (assumption violated?)')
        rounds += 1
        for x in targets:
            T = nq[x] + 1               # variant order 1..m-1
            v = F[x][T]
            nq[x] += 1
            sq[x] += v
            Q += 1
            if v != o[x]:
                D.add(x)
            if x not in seen:
                seen.add(x)
                queried_people.append(x)
    valid, regret = true_valid_regret(F, K)
    lab_end = labels_box(L, U, k)
    res = dict(Q=Q, rounds=rounds, K=sorted(K), D=sorted(D), valid=valid, regret=regret,
               ambig_end=lab_end.count('AMBIG'), n_people_queried=len(seen),
               collapsed=(s is not None and len(D) >= s))
    if record:
        res['queried_people'] = queried_people
        res['nq'] = nq
    return res


# ----------------------------------------------------------------------------
# OPT* (answers known, box certificate) and LB_const (Theorem 5)
# ----------------------------------------------------------------------------
def opt_box(F, k, eps, gamma=0.0, clip=False):
    m = len(F[0])
    nv = m - 1
    g8 = gamma * m
    prof = collections.Counter()
    for f in F:
        o = f[0]
        lo, hi = bounds(o, eps, clip)
        vals = sorted(f[1:])
        Lb = tuple(o + sum(vals[nv - q:]) + (nv - q) * lo for q in range(m))
        Ub = tuple(o + sum(vals[:q]) + (nv - q) * hi for q in range(m))
        prof[(Lb, Ub)] += 1
    profiles = list(prof.items())
    thresholds = sorted({x for (Lb, _), _c in profiles for x in Lb})
    best = INF
    best_t = None
    for t in thresholds:
        base = 0
        forced_in = 0
        deltas = []          # (delta, count) for people who may go either way
        feasible = True
        forced_in_cost = 0
        for (Lb, Ub), c in profiles:
            a = next((q for q in range(m) if Lb[q] >= t), None)
            b = next((q for q in range(m) if Ub[q] <= t + g8), None)
            if a is None and b is None:
                feasible = False
                break
            if b is None:
                forced_in += c
                forced_in_cost += a * c
            elif a is None:
                base += b * c
            else:
                base += b * c
                deltas.append((a - b, c))
        if not feasible or forced_in > k:
            continue
        need = k - forced_in
        avail = sum(c for _, c in deltas)
        if avail < need:
            continue
        deltas.sort()
        cost = base + forced_in_cost
        for d, c in deltas:
            if need == 0:
                break
            take = min(c, need)
            cost += d * take
            need -= take
        if cost < best:
            best = cost
            best_t = t / m
    return best, best_t


def const_instance(F):
    m = len(F[0])
    return [[f[0]] * m for f in F]


def lb_const(F, k, eps, gamma=0.0, clip=False):
    return opt_box(const_instance(F), k, eps, gamma, clip)[0]


# ----------------------------------------------------------------------------
# Theorem 3 bound (no clip; only meaningful when A2 holds)
# ----------------------------------------------------------------------------
def thm3_bound(F, k, eps, gamma=0.0):
    m = len(F[0])
    nv = m - 1
    mu = [Fraction(sum(f), m) for f in F]
    srt = sorted(mu, reverse=True)
    hi_t, lo_t = srt[k - 1], srt[k]
    rho = [Fraction((nv - q) * eps, m) for q in range(m)]
    g = Fraction(gamma).limit_denominator(1000)

    def N(delta):
        for q in range(m):
            if rho[q] < delta / 2 or rho[q] <= g / 2:
                return q
        return nv

    cands = {lo_t, hi_t}
    for x in mu:
        for r in rho:
            for th in (x - 2 * r, x + 2 * r):
                if lo_t <= th <= hi_t:
                    cands.add(th)
    cs = sorted(cands)
    cands |= {(a + b) / 2 for a, b in zip(cs, cs[1:])}
    best = None
    for th in cands:
        val = 2 * sum(N(abs(x - th)) for x in mu)
        if best is None or val < best[0]:
            best = (val, th)
    return best[0], float(best[1])


# ----------------------------------------------------------------------------
# rank by o, 0 queries
# ----------------------------------------------------------------------------
def sort_by_o(F, k, trials=20000, seed=0, exact_limit=300000):
    n = len(F)
    o = [f[0] for f in F]
    mu = [sum(f) for f in F]
    m = len(F[0])
    order = sorted(range(n), key=lambda i: (-o[i], i))
    vf, rf = true_valid_regret(F, order[:k])
    ok = o[order[k - 1]]
    A = [i for i in range(n) if o[i] > ok]
    G = [i for i in range(n) if o[i] == ok]
    out = [i for i in range(n) if o[i] < ok]
    r = k - len(A)
    minA = min((mu[i] for i in A), default=INF)
    maxout = max((mu[i] for i in out), default=-INF)

    def eval_subset(S):
        Sset = set(S)
        a = min(minA, min(mu[i] for i in S))
        b = max(maxout, max((mu[i] for i in G if i not in Sset), default=-INF))
        return a >= b, max(0, b - a) / m

    tot = math.comb(len(G), r)
    if tot <= exact_limit:
        nv_ = 0
        reg = 0.0
        for S in itertools.combinations(G, r):
            v, rg = eval_subset(S)
            nv_ += v
            reg += rg
        p, er, how = nv_ / tot, reg / tot, 'exact'
    else:
        rnd = random.Random(seed)
        nv_ = 0
        reg = 0.0
        for _ in range(trials):
            v, rg = eval_subset(rnd.sample(G, r))
            nv_ += v
            reg += rg
        p, er, how = nv_ / trials, reg / trials, 'MC%d' % trials
    return dict(valid_file_order=vf, regret_file_order=rf, p_valid=p, e_regret=er,
                boundary_score=ok, boundary_group=len(G), slots=r, how=how)


# ----------------------------------------------------------------------------
# pilot statistics (sec 7.4)
# ----------------------------------------------------------------------------
def binom_cdf(x, n, p):
    if x < 0:
        return 0.0
    if x >= n:
        return 1.0
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(x + 1))


def _bisect(f, target, lo=0.0, hi=1.0, decreasing=True, it=200):
    for _ in range(it):
        mid = (lo + hi) / 2
        v = f(mid)
        if (v > target) == decreasing:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def cp_upper(x, n, alpha=0.05):
    """one-sided (1-alpha) Clopper-Pearson upper bound."""
    if x >= n:
        return 1.0
    return _bisect(lambda p: binom_cdf(x, n, p), alpha, decreasing=True)


def cp_lower(x, n, alpha=0.05):
    """one-sided (1-alpha) Clopper-Pearson lower bound."""
    if x <= 0:
        return 0.0
    return _bisect(lambda p: 1 - binom_cdf(x - 1, n, p), alpha, decreasing=False)


def binom_quantile(n, p, q):
    c = 0.0
    for s in range(n + 1):
        c += math.comb(n, s) * p ** s * (1 - p) ** (n - s)
        if c >= q:
            return s
    return n


def wilks_r(n, beta0, alpha=0.05):
    best = 0
    for r in range(1, n + 1):
        if 1 - binom_cdf(r - 1, n, beta0) >= 1 - alpha:
            best = r
        else:
            break
    return best


def pilot_stats(F, alpha=0.05):
    n = len(F)
    swing = [max(abs(v - f[0]) for v in f) for f in F]
    nF = sum(1 for s in swing if s > 0)
    pi_u = cp_upper(nF, n, alpha)
    out = dict(n=n, swingers=nF, pi_hat=nF / n, pi_upper_95=pi_u,
               pi_two_sided_95=(cp_lower(nF, n, alpha / 2), cp_upper(nF, n, alpha / 2)),
               s95_new_set_n300=binom_quantile(n, pi_u, 0.95))
    out['beta'] = {}
    for e in (10, 20, 25, 30, 40, 42):
        c = sum(1 for s in swing if s > e)
        within = sum(1 for s in swing if 0 < s <= e)
        out['beta'][e] = dict(count_swing_gt_eps=c, beta_hat=c / n, beta_upper_95=cp_upper(c, n, alpha),
                              p_hat_within_among_F=within / nF if nF else None,
                              p_lower_95=cp_lower(within, nF, alpha) if nF else None)
    desc = sorted(swing, reverse=True)
    out['wilks'] = {}
    for b0 in (0.05, 0.10):
        r = wilks_r(n, b0, alpha)
        out['wilks'][b0] = dict(r=r, eps_hat=desc[r - 1])
    out['dkw_95'] = math.sqrt(math.log(2 / alpha) / (2 * n))
    out['swing_desc_top25'] = desc[:25]
    # swing propensity by score level (relevant to Theorem P: it conditions on o)
    lv = collections.defaultdict(lambda: dict(n=0, swingers=0, swing_gt_20=0, swing_gt_25=0))
    for f, s in zip(F, swing):
        d = lv[f[0]]
        d['n'] += 1
        d['swingers'] += s > 0
        d['swing_gt_20'] += s > 20
        d['swing_gt_25'] += s > 25
    out['by_level'] = {o: lv[o] for o in sorted(lv, reverse=True)}
    return out


# ----------------------------------------------------------------------------
# self tests on the instances quoted in the draft
# ----------------------------------------------------------------------------
def selftest():
    ok = True

    def check(name, got, want):
        nonlocal ok
        flag = got == want
        ok &= flag
        print('%-58s got=%-10s want=%-10s %s' % (name, got, want, 'OK' if flag else 'FAIL'))

    # Theorem 6: k-1 very high, b tied at v, rest very low, all constant
    for (n, k, b, m, want) in [(30, 3, 10, 8, 70), (50, 5, 20, 4, 60)]:
        o = [80] * (k - 1) + [50] * b + [20] * (n - k + 1 - b)
        F = [[x] * m for x in o]
        r = run_cert(F, k, 10)
        check('Thm6 (n,k,b,m)=(%d,%d,%d,%d) ALG' % (n, k, b, m), r['Q'], want)
        check('Thm6 (n,k,b,m)=(%d,%d,%d,%d) LB_const' % (n, k, b, m), lb_const(F, k, 10), want)
        check('Thm6 (n,k,b,m)=(%d,%d,%d,%d) b' % (n, k, b, m), band_b(F, k, 10)[0], b)
        check('Thm6 (n,k,b,m)=(%d,%d,%d,%d) b_s (s=2)' % (n, k, b, m), band_bs(F, k, 10, 2)[0], b)
    # Proposition 7 instance
    F = [[50, 40, 40, 40, 40, 40, 40, 60], [34] + [44] * 7]
    check('Prop7 CERT-TOPK queries', run_cert(F, 1, 10)['Q'], 14)
    check('Prop7 OPT*', opt_box(F, 1, 10)[0], 1)
    # counterexample to ">= b on every instance"
    F = [[50] + [58] * 7] + [[40] * 8 for _ in range(100)]
    check('counterexample b', band_b(F, 1, 8)[0], 101)
    check('counterexample CERT-TOPK', run_cert(F, 1, 8)['Q'], 4)
    check('counterexample OPT*', opt_box(F, 1, 8)[0], 2)

    # random small instances: validity, bounds, OPT* <= ALG, only AMBIG queried
    rnd = random.Random(1)
    viol = collections.Counter()
    runs = 0
    for trial in range(400):
        m = rnd.choice([4, 8])
        n = rnd.randint(4, 14)
        k = rnd.randint(1, n - 1)
        eps = rnd.choice([4, 8, 12, 20])
        o = [rnd.choice(range(0, 101, 4)) for _ in range(n)]
        F = []
        swingers = rnd.sample(range(n), rnd.randint(0, n // 2))
        for i in range(n):
            if i in swingers:
                F.append([o[i]] + [min(100, max(0, o[i] + rnd.choice([-eps, -eps // 2, 0, eps // 2, eps])))
                                   for _ in range(m - 1)])
            else:
                F.append([o[i]] * m)
        nF = sum(1 for f in F if any(v != f[0] for v in f))
        s = nF + 2
        b, labb = band_b(F, k, eps)
        bs, labs = band_bs(F, k, eps, s)
        for clip in (False, True):
            for gamma in (0, 2):
                r = run_cert(F, k, eps, gamma=gamma, clip=clip, record=True)
                runs += 1
                ok_valid = r['valid'] if gamma == 0 else r['regret'] <= gamma
                viol['invalid'] += not ok_valid
                if not clip and gamma == 0:
                    viol['Q>(m-1)b'] += r['Q'] > (m - 1) * b
                    viol['Q>(m-1)b_s'] += r['Q'] > (m - 1) * bs
                    viol['queried non-AMBIG (Lemma 3)'] += any(labb[x] != 'AMBIG' for x in r['queried_people'])
                    viol["queried non-AMBIG (Lemma 3')"] += any(labs[x] != 'AMBIG' for x in r['queried_people'])
                    t3, _ = thm3_bound(F, k, eps)
                    viol['Q>Thm3'] += r['Q'] > t3
                viol['OPT*>ALG'] += opt_box(F, k, eps, gamma, clip)[0] > r['Q']
                # with known s = |F| (collapse) the answer must stay valid
                r2 = run_cert(F, k, eps, gamma=gamma, clip=clip, s=nF)
                viol['invalid with s=|F|'] += not (r2['valid'] if gamma == 0 else r2['regret'] <= gamma)
    print('random instances: %d runs, violations: %s' % (runs, dict(viol)))
    ok &= sum(viol.values()) == 0
    print('SELFTEST', 'PASSED' if ok else 'FAILED')
    return ok


# ----------------------------------------------------------------------------
# main experiment
# ----------------------------------------------------------------------------
CONFIGS = [
    dict(name='eps=42', eps=42),
    dict(name='eps=42, s=|F|', eps=42, s='F'),
    dict(name='eps=42, clip', eps=42, clip=True),
    dict(name='eps=25', eps=25),
    dict(name='eps=25, clip', eps=25, clip=True),
    dict(name='eps=20', eps=20),
    dict(name='eps=25, gamma=2.5', eps=25, gamma=2.5),
    dict(name='eps=25, gamma=5', eps=25, gamma=5),
]


def experiment(F, ks=(5, 10, 20), n_perm=20, out=None):
    n = len(F)
    m = len(F[0])
    swing = [max(abs(v - f[0]) for v in f) for f in F]
    nF = sum(1 for s in swing if s > 0)
    rows = []
    for k in ks:
        for cfg in CONFIGS:
            eps = cfg['eps']
            clip = cfg.get('clip', False)
            gamma = cfg.get('gamma', 0.0)
            s = nF if cfg.get('s') == 'F' else None
            a2_viol = sum(1 for x in swing if x > eps)
            b, labb = band_b(F, k, eps)
            bs, labs = band_bs(F, k, eps, nF)
            b_clip, _ = band_b(F, k, eps, clip=True)
            alg = run_cert(F, k, eps, gamma=gamma, clip=clip, s=s, record=True)
            alg1 = run_cert(F, k, eps, gamma=gamma, clip=clip, s=s, rule='wider')
            perm_Q = []
            perm_valid = 0
            perm_regret = 0.0
            for p in range(n_perm):
                rk = list(range(n))
                random.Random(1000 + p).shuffle(rk)
                rp = run_cert(F, k, eps, gamma=gamma, clip=clip, s=s, rank=rk)
                perm_Q.append(rp['Q'])
                perm_valid += rp['valid']
                perm_regret = max(perm_regret, rp['regret'])
            opt, opt_t = opt_box(F, k, eps, gamma, clip)
            lbc = lb_const(F, k, eps, gamma, clip)
            alg_const = run_cert(const_instance(F), k, eps, gamma=gamma, clip=clip)['Q']
            t3 = thm3_bound(F, k, eps, gamma)[0] if (a2_viol == 0 and not clip) else None
            row = dict(k=k, config=cfg['name'], eps=eps, clip=clip, gamma=gamma, s=s,
                       a2_violations=a2_viol, b=b, b_s=bs, b_clip=b_clip,
                       bound_b=(m - 1) * b, bound_bs=(m - 1) * bs, thm3=t3,
                       ALG=alg['Q'], ALG_pct=round(100 * alg['Q'] / (n * (m - 1)), 1),
                       ALG_perm_min=min(perm_Q), ALG_perm_median=sorted(perm_Q)[len(perm_Q) // 2],
                       ALG_perm_max=max(perm_Q), ALG_perm_valid='%d/%d' % (perm_valid, n_perm),
                       ALG_perm_regret_max=perm_regret,
                       queried_outside_band_b=sum(labb[x] != 'AMBIG' for x in alg['queried_people']),
                       queried_outside_band_bs=sum(labs[x] != 'AMBIG' for x in alg['queried_people']),
                       ALG1=alg1['Q'], OPT=opt, LB_const=lbc, ALG_on_const=alg_const,
                       ALG_over_OPT=round(alg['Q'] / opt, 3) if opt else None,
                       people_queried=alg['n_people_queried'], swingers_found=len(alg['D']),
                       ambig_end=alg['ambig_end'], valid=alg['valid'], regret=alg['regret'],
                       ALG1_valid=alg1['valid'], ALG1_regret=alg1['regret'])
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    srt = {k: sort_by_o(F, k) for k in ks}
    for k in ks:
        print('SORT_BY_O k=%d %s' % (k, json.dumps(srt[k])), flush=True)
    ps = pilot_stats(F)
    print('PILOT_STATS d3 ' + json.dumps(ps), flush=True)
    # bands with the old +-eps convention, for comparison with d3_summary.md sec 9
    old = {e: {k: band_b(F, k, e, h0=False)[0] for k in ks} for e in (20, 25, 40, 42)}
    print('BAND_PLUS_MINUS_EPS ' + json.dumps(old), flush=True)
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, 'rows.json'), 'w', encoding='utf-8') as fh:
            json.dump(dict(rows=rows, sort_by_o=srt, pilot=ps, band_pm_eps=old), fh, indent=1,
                      ensure_ascii=False, default=str)
    return rows, srt, ps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--d3')
    ap.add_argument('--out')
    ap.add_argument('--perm', type=int, default=20)
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.d3:
        ids, F = load_d3(a.d3)
        print('loaded %d resumes x %d variants' % (len(F), len(F[0])))
        experiment(F, n_perm=a.perm, out=a.out)


if __name__ == '__main__':
    main()
