"""Item 4 of the paper check: numeric checks of the math in the draft (Lemma 1/Theorem 1/Theorem 2).
These support, but do not replace, the hand proofs written in paper_check_report.md.
Pure Python. Usage: python -I check_math_numeric.py
"""
import math

def NC(T, eps, s, dl):
    a = max(1, 2*eps/T); c = max(1, math.log(2*s/dl)); return math.ceil(2*a*(c + 2*math.log(4*a*c)))
def NH(T, eps, s, dl):
    b = max(1, 8*eps**2/T**2); c = max(1, math.log(4*s/dl)); return math.ceil(2*b*(c + 2*math.log(4*b*c)))

print('== Theorem 1: union bound  s * sum_x 2*delta_x  with delta_x = delta/(2 s x(x+1))')
for s, d in [(57, 0.01), (7, 0.05)]:
    tot = s * sum(2 * d / (2*s*x*(x+1)) for x in range(1, 10**6))
    print(f'  s={s} delta={d}: sum over x<1e6 = {tot:.8f} (-> delta)')

print('\n== Elementary fact: A,C>=1 and q >= 2A(C+2 ln 4AC)  =>  q >= A(C + 2 ln(q+1))')
bad = 0; tested = 0
for A in [1, 1.5, 2, 3, 5, 10, 50, 100, 1e3, 1e4, 1e6]:
    for C in [1, 1.2, 2, 3, 5, 8, 12, 20, 50, 100]:
        q0 = 2*A*(C + 2*math.log(4*A*C))
        for q in [q0, q0*1.01, q0*2, q0*10, q0*1e3]:
            tested += 1; bad += q < A*(C + 2*math.log(q+1))
        bad += q0 < 2*A - 1
print(f'  violations: {bad} of {tested} grid points')

print('\n== After N_C (N_H) answers the C (H) interval is narrower than T; and N_H >= N_C')
viol = 0; tested = 0
for T in [0.01, 0.05, 0.1, 0.5, 1, 2.5, 5, 10, 50]:
    for e in [0.5, 1, 5, 20, 42]:
        for ss in [1, 10, 57, 100, 1000]:
            for d in [0.1, 0.01, 1e-3, 1e-6]:
                for N, width in [(NC(T, e, ss, d), lambda x, dx: 2*e*min(1, math.log(1/dx)/x)),
                                 (NH(T, e, ss, d), lambda x, dx: 2*e*math.sqrt(2*math.log(2/dx)/x))]:
                    for x in [N, N+1, 2*N, 10*N]:
                        dx = d / (2*ss*x*(x+1)); tested += 1
                        viol += width(x, dx) >= T
                viol += 1000 * (NH(T, e, ss, d) < NC(T, e, ss, d))
print(f'  violations: {viol} of {tested} checks')

print('\n== Theorem 2 example in the draft: n=300, s=57, eps=42, delta=0.01')
n, s, eps, dl = 300, 57, 42, 0.01
for D in (1, 2, 5, 10, 20):
    nc, nh = NC(D/2, eps, s, dl), NH(D/2, eps, s, dl)
    print(f'  Delta={D:>2}: N_C(Delta/2)={nc:>7} N_H(Delta/2)={nh:>9}  2Y = {2*((n-s)*nc + s*nh):.3g}   [draft: Delta=10 -> about 4.2e6]')
print(f'  nM at d=60 = {300*(2**60-1):.3g}   [draft: about 3.5e20]')

print('\n== O-form of Theorem 2: Y / (n r l + s r^2 l), old l = log(e + s eps/(delta Delta)) vs new l = log(e + s r/delta)')
print('   (bounded ratio = the O-claim holds; ratio growing without limit = it fails)')
print('   rows 1-3: eps/Delta -> 0 with s/delta -> inf (old l fails, new l bounded)')
print('   rows 4-7: eps/Delta large (both bounded; the ratio rises and then levels off near 64*4 = 256 from the constants in N_H)')
for ss, d, ratio in [(100, 0.01, 1e-3), (1000, 1e-6, 1e-9), (1e5, 1e-9, 1e-15),
                     (57, 0.01, 4.2), (57, 0.01, 100), (57, 0.01, 1e4), (57, 0.01, 1e8)]:
    Dl = 1.0; e = ratio*Dl; nn = 10*ss
    Y = (nn-ss)*NC(Dl/2, e, ss, d) + ss*NH(Dl/2, e, ss, d)
    r = max(1, e/Dl); l_old = math.log(math.e + ss*e/(d*Dl)); l_new = math.log(math.e + ss*r/d)
    print(f'  s={ss:g} delta={d:g} eps/Delta={ratio:g}: old {Y/(nn*r*l_old + ss*r*r*l_old):7.2f}   new {Y/(nn*r*l_new + ss*r*r*l_new):5.2f}')

print('\n== M = 7 (d = 3): do C and H always CONTAIN D?  (scale eps = 1)')
print('   C: same centre o as D (no change seen) -> need half(C) >= half(D) = (M-x)/M')
print('   H: centre S/x is up to (M-x)/M from D centre -> need half(H) >= 2(M-x)/M')
M = 7
for s in (1, 57):
    for d in (0.01, 0.05, 0.5, 0.999999):
        worstC = min((min(1, math.log(2*s*x*(x+1)/d)/x) - (M-x)/M, x) for x in range(1, M+1))
        worstH = min((math.sqrt(2*math.log(4*s*x*(x+1)/d)/x) / (2*(M-x)/M), x) for x in range(1, M))
        print(f'  s={s:>2} delta={d:<8g}: min C margin {worstC[0]:+.3f} at x={worstC[1]} | '
              f'min H ratio {worstH[0]:.2f} at x={worstH[1]} -> contains: {worstC[0] >= 0 and worstH[0] >= 1}')
for s in (1, 57):
    print(f'  s={s}, delta->1, per x:')
    for x in range(1, M+1):
        dx = 0.999999/(2*s*x*(x+1))
        c = min(1, math.log(1/dx)/x); hD = (M-x)/M
        h = math.sqrt(2*math.log(2/dx)/x); need = 2*(M-x)/M
        hs = f'H {h:.3f} vs need {need:.3f} (x{h/need:.2f})' if x < M else 'H n/a (D is a point)'
        print(f'    x={x}: C {c:.3f} vs D {hD:.3f} | {hs}')
