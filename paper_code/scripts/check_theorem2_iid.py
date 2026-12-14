"""Numeric checks of the analysis in the Dec 2026 paper (independent draws from P, no cap M).

Checks, all pure Python (no packages):
  1. Union bound in Theorem 1: s * sum_x 2*delta_x = delta, with delta_x = delta / (2 s x (x+1)).
  2. N_H(T) >= N_C(T) for every T (used for unstable candidates while they still use C_i).
  3. The elementary fact in the proof of Theorem 2:
     A, C >= 1 and q >= 2A(C + 2 ln 4AC)  imply  q >= A(C + 2 ln(q+1)).
  4. Step (ii) of the proof: for every x >= N_C(T) the no-change half-width eps*ln(1/delta_x)/x < T/2
     (width < T), and for every x >= N_H(T) the Hoeffding half-width eps*sqrt(2 ln(2/delta_x)/x) < T/2.
     Checked on a grid of eps, T, s, delta, for x = N..N+20000, x = kN (k <= 1000), and powers of two up to 2^40.
  5. The example after Theorem 2: n=300, s=57, eps=42, delta=0.01, Delta=10 gives about 4.2e6 queries,
     and exhaustive scoring at d=60 costs about 3.5e20.
Usage: python check_theorem2_iid.py
"""
import math

def NC(T, eps, s, dl):
    a = max(1.0, 2 * eps / T); c = max(1.0, math.log(2 * s / dl)); return math.ceil(2 * a * (c + 2 * math.log(4 * a * c)))

def NH(T, eps, s, dl):
    b = max(1.0, 8 * eps ** 2 / T ** 2); c = max(1.0, math.log(4 * s / dl)); return math.ceil(2 * b * (c + 2 * math.log(4 * b * c)))

def dx(x, s, dl): return dl / (2 * s * x * (x + 1))
def half_C(x, eps, s, dl): return eps * min(1.0, math.log(1 / dx(x, s, dl)) / x)
def half_H(x, eps, s, dl): return eps * math.sqrt(2 * math.log(2 / dx(x, s, dl)) / x)

ok_all = True
def report(name, ok, detail=""):
    global ok_all; ok_all &= ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

# 1. union bound
worst = 0.0
for s in (1, 7, 57, 100, 1000):
    for dl in (0.5, 0.1, 0.01, 1e-6):
        tot = s * sum(2 * dx(x, s, dl) for x in range(1, 2_000_001))
        tail = s * 2 * dl / (2 * s) / 2_000_001          # sum over x > X of 1/(x(x+1)) = 1/(X+1)
        worst = max(worst, abs(tot + tail - dl) / dl)
report("union bound: s * sum_x 2 delta_x = delta", worst < 1e-9, f"max relative error {worst:.1e}")

# grid used by checks 2 and 4
EPS = (0.5, 1, 5, 20, 42, 100); TS = (0.01, 0.05, 0.1, 0.5, 1, 5, 10, 50, 200); SS = (1, 10, 57, 100, 1000); DLS = (0.5, 0.1, 0.01, 1e-4)
grid = [(e, T, s, d) for e in EPS for T in TS for s in SS for d in DLS]

# 2. N_H >= N_C
bad = [g for g in grid if NH(g[1], g[0], g[2], g[3]) < NC(g[1], g[0], g[2], g[3])]
report("N_H(T) >= N_C(T)", not bad, f"{len(grid)} grid points, {len(bad)} violations")

# 3. elementary fact
bad = 0; cnt = 0
for A in (1, 1.5, 2, 5, 10, 100, 1e4, 1e6):
    for C in (1, 1.5, 3, 10, 30, 100):
        q0 = 2 * A * (C + 2 * math.log(4 * A * C))
        for f in (1, 1.0001, 1.5, 2, 10, 1e3, 1e6):
            q = q0 * f; cnt += 1
            if q < A * (C + 2 * math.log(q + 1)): bad += 1
report("A,C>=1, q>=2A(C+2ln4AC) => q>=A(C+2ln(q+1))", bad == 0, f"{cnt} cases, {bad} violations")

# 4. widths after N_C / N_H queries
def xs_from(N):
    out = set(range(N, N + 20001)) | {N * k for k in range(1, 1001)}
    p = 1
    while p < 2 ** 40:
        if p >= N: out.add(p)
        p *= 2
    return sorted(out)
badC = badH = 0
for e, T, s, d in grid:
    nc, nh = NC(T, e, s, d), NH(T, e, s, d)
    if any(2 * half_C(x, e, s, d) >= T for x in xs_from(nc)): badC += 1
    if any(2 * half_H(x, e, s, d) >= T for x in xs_from(nh)): badH += 1
report("x >= N_C(T)  =>  no-change width < T", badC == 0, f"{len(grid)} grid points, {badC} violations")
report("x >= N_H(T)  =>  Hoeffding width < T", badH == 0, f"{len(grid)} grid points, {badH} violations")

# 5. example after Theorem 2
n, s, eps, dl, Delta = 300, 57, 42, 0.01, 10
nc, nh = NC(Delta / 2, eps, s, dl), NH(Delta / 2, eps, s, dl)
X = 2 * ((n - s) * nc + s * nh)
print(f"       N_C(Delta/2) = {nc:,}, N_H(Delta/2) = {nh:,}, bound (7) = {X:,}")
report("example: bound (7) is about 4.2e6", round(X / 1e6, 1) == 4.2, f"{X:,}")
ex = n * (2 ** 60 - 1)
report("example: exhaustive scoring at d = 60 is about 3.5e20", round(ex / 1e20, 1) == 3.5, f"{ex:.3e}")

print("\nALL PASS" if ok_all else "\nSOME CHECKS FAILED")
