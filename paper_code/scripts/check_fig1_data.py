"""Check the numbers plotted in Fig. 1 against results.csv on this machine (pure Python, no numpy/matplotlib).
Fig. 1 was drawn by fig1/make_fig.py from the cloud run's JSON files (not on this machine).
This recomputes, for the same 4 panels: mean Q (solid line), mean of the per-run Theorem 2 bound `full`
(dashed line) and the log-log slope printed in each panel. Bootstrap CIs are not recomputed (they need numpy's RNG).
Usage: python -I check_fig1_data.py [path/to/results.csv]
"""
import csv, math, sys, collections
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'synthetic' / 'synthetic' / 'results' / 'results.csv'
rows = list(csv.DictReader(open(path)))
panels = [('(a)', 's', 'Fig: slope +1.03'), ('(b)', 'eps', 'Fig: slope +1.90'),
          ('(c)', 'gap_grid', 'Fig: slope -1.59'), ('(d)', 'n_prop', 'Fig: slope +1.24')]

def slope(xs, ys):
    mx, my = sum(xs)/len(xs), sum(ys)/len(ys)
    return sum((a-mx)*(b-my) for a, b in zip(xs, ys)) / sum((a-mx)**2 for a in xs)

print('input:', path)
for tag, sw, note in panels:
    g = collections.defaultdict(list)
    for r in rows:
        if r['sweep'] == sw: g[float(r['value'])].append((float(r['Q']), float(r['full'])))
    xs = sorted(g); pts = []
    print(f'\n{tag} {sw}   [{note}]')
    for x in xs:
        q = [a for a, _ in g[x]]; f = [b for _, b in g[x]]
        mq, mf = sum(q)/len(q), sum(f)/len(f)
        worst = max(a/b for a, b in g[x])
        pts.append((x, mq))
        print(f'  x={x:<6g} runs={len(q):>3}  mean Q={mq:>12,.0f}  mean bound={mf:>12,.0f}  '
              f'dashed above solid: {mf > mq}  max per-run Q/bound={worst:.3f}')
    print(f'  slope {slope([math.log(x) for x, _ in pts], [math.log(y) for _, y in pts]):+.3f}')
print('\nNote: "dashed above solid" compares MEANS only. That no single run exceeded its bound is shown by'
      '\nmax per-run Q/bound < 1 above (and by check_synthetic.log: Q > full in 0 of 4,500 rows).')
