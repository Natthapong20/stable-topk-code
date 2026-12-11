"""Item 1 of the paper check: real d3 numbers quoted in the draft.
Pure Python. Usage: python -I check_real_data.py [path/to/d3_main_n300_vary_T.csv]
Default path: <project>/testdata300resumes/d3_main_n300_vary_T.csv
"""
import csv, collections, statistics, sys, hashlib
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'testdata300resumes' / 'd3_main_n300_vary_T.csv'
print('input:', path)
print('md5  :', hashlib.md5(path.read_bytes()).hexdigest())

r = list(csv.DictReader(open(path, encoding='utf-8-sig')))
g = collections.defaultdict(dict)
for x in r:
    assert x['valid_output'] == 'True'
    g[x['base_resume_id']][int(x['T_mask'])] = int(x['score'])
print('rows', len(r), '| resumes', len(g), '| all have 8 versions:', all(len(v) == 8 for v in g.values()))

o = {i: v[0] for i, v in g.items()}
mu = {i: F(sum(v.values()), 8) for i, v in g.items()}          # exact
dev = {i: max(abs(s - v[0]) for s in v.values()) for i, v in g.items()}
uns = [i for i in g if dev[i] > 0]
print('\n[draft: 57/300 unstable]          unstable =', len(uns), f'({100*len(uns)/len(g):.1f}%)')
print('[draft: max swing 42]             max |f - o| =', max(dev.values()))
md = statistics.median(abs(mu[i] - o[i]) for i in uns)
print('[draft: median |mu-o| = 5.6]      median over unstable =', float(md))

srt = sorted(mu.values(), reverse=True)
print('[draft: 18 tied at mu = 92]       count mu == 92 =', sum(1 for x in srt if x == 92), '| top value =', float(srt[0]))
print('[draft: 55 distinct mu]           distinct =', len(set(srt)))
print('[draft: Delta at k=18,19,20,24,25 = 1.25,1.25,4.5,1.75,1.25]')
for k in range(15, 27):
    print(f'    k={k}: Delta = {float(srt[k-1] - srt[k])}')
print('    k <= 25 with Delta > 0:', [k for k in range(1, 26) if srt[k-1] > srt[k]])

ids = sorted(g, key=lambda i: -mu[i])
ob = sorted(o.values(), reverse=True)
bo = sorted(g, key=lambda i: -o[i])
k = 20
print(f'[draft: base-score ranking gives correct top-20]  o_20 = {ob[k-1]}, o_21 = {ob[k]}, '
      f'top-20 by o == true top-20: {set(bo[:k]) == set(ids[:k])}')
print('\nnM for d = 3: n*M =', len(g) * 7, '| total LLM calls in file =', len(r))
