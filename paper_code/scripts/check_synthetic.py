"""Item 2 of the paper check: synthetic (d = 20) numbers quoted in the draft.
Pure Python. Usage: python -I check_synthetic.py [path/to/results.csv]
Default path: <project>/synthetic/synthetic/results/results.csv
"bound" = column `full` (per-instance Theorem 2 bound), same as plot_results.py.
Slopes = least-squares fit of log(mean Q) on log(value), same as plot_results.py.
"""
import csv, math, statistics, collections, sys, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'synthetic' / 'synthetic' / 'results' / 'results.csv'
print('input:', path)
print('md5  :', hashlib.md5(path.read_bytes()).hexdigest(), '(VERSIONS.txt says aa56811f3602f47e516784d0d2eb5b92)')

rows = list(csv.DictReader(open(path)))
for r in rows:
    for k in ('Q', 'full', 'short', 'value', 'nM'):
        r[k] = float(r[k])
uniq = {}
for r in rows:
    uniq[(r['n'], r['s'], r['eps'], r['gap'], r['grid'], r['delta'], r['seed'])] = r
print('\nrows', len(rows), '| [draft: 4,200 distinct runs] unique =', len(uniq))
print('[draft: 0 wrong]           wrong (unique runs) =', sum(r['correct'] != 'True' for r in uniq.values()))
print('[draft: none above bound]  Q > full:', sum(r['Q'] > r['full'] for r in rows), '| Q > short:', sum(r['Q'] > r['short'] for r in rows))

B = [r for r in rows if r['sweep'] == 's' and r['value'] == 100]
q = [r['Q'] for r in B]; mQ = sum(q) / len(q)
rat = [r['full'] / r['Q'] for r in B]
print('\nbaseline runs:', len(B))
print('[draft: mean 100,287]       mean Q =', mQ)
print('[draft: median 36,594]      median Q =', statistics.median(q))
print('[draft: 0.019% of nM]       mean/nM =', f'{100*mQ/B[0]["nM"]:.4f}%', '| nM =', B[0]['nM'])
print('[draft: 12.2x on average]   mean(bound)/mean(Q) =', f'{sum(r["full"] for r in B)/len(B)/mQ:.3f}',
      '| mean of per-run ratios =', f'{sum(rat)/len(rat):.2f}', '| median ratio =', f'{statistics.median(rat):.2f}')
print('[draft v3+: never less than 2.99x at base] min per-run ratio at base =', f'{min(rat):.4f}')
allr = sorted(rows, key=lambda r: r['full'] / r['Q'])
print('[draft: smallest ratio over all runs 1.17] tightest runs:')
for r in allr[:3]:
    print(f"    {r['sweep']} value={r['value']} seed={r['seed']} Q={r['Q']:.0f} bound={r['full']:.0f} ratio={r['full']/r['Q']:.3f}")

def means(sw):
    d = collections.defaultdict(list)
    for r in rows:
        if r['sweep'] == sw: d[r['value']].append(r['Q'])
    return sorted((v, sum(x)/len(x), len(x)) for v, x in d.items())

def slope(xs, ys):
    mx, my = sum(xs)/len(xs), sum(ys)/len(ys)
    return sum((a-mx)*(b-my) for a, b in zip(xs, ys)) / sum((a-mx)**2 for a in xs)

print('\nslopes (log-log)  [draft: s +1.03, eps +1.90, gap_grid -1.59, gap_rand -0.59, n_prop +1.24, n_fixed -0.02]')
for sw in ['s', 'eps', 'gap_grid', 'gap_rand', 'n_prop', 'n_fixed']:
    m = means(sw)
    print(f'  {sw:9s} slope {slope([math.log(v) for v,_,_ in m], [math.log(x) for _,x,_ in m]):+.3f}  points',
          [(v, round(x), c) for v, x, c in m])
m = {v: x for v, x, _ in means('gap_grid')}
print('  [draft: -2.12 on 0.1-0.2] gap_grid two-point slope:',
      f'{(math.log(m[0.2]) - math.log(m[0.1])) / (math.log(0.2) - math.log(0.1)):+.3f}')

m = means('delta'); x = [math.log(1/v) for v, _, _ in m]; y = [mq for _, mq, _ in m]
mx, my = sum(x)/len(x), sum(y)/len(y)
r = sum((a-mx)*(b-my) for a, b in zip(x, y)) / math.sqrt(sum((a-mx)**2 for a in x) * sum((b-my)**2 for b in y))
print('\n[draft: r = 0.999] mean Q vs log(1/delta): r =', f'{r:.4f}', [(v, round(q)) for v, q, _ in m])
D = collections.defaultdict(dict)
for rr in rows:
    if rr['sweep'] == 'delta': D[int(rr['seed'])][rr['value']] = rr['Q']
pairs = [(D[s][0.001], D[s][0.1]) for s in D]
print('[draft: 98/100, median ratio 1.19] paired seeds', len(pairs), '| Q(0.001) > Q(0.1):',
      sum(a > b for a, b in pairs), '| equal:', sum(a == b for a, b in pairs),
      '| median ratio', f'{statistics.median(a/b for a, b in pairs):.3f}')
print('seeds per point:', dict(collections.Counter((r['sweep'], r['value']) for r in rows).most_common(3)), '...')
