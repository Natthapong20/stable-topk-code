"""Row-by-row comparison of the cloud synthetic run (cloud_build/data/results*.json, used for Fig. 1, Table II and
Section VI-B) with the Mac run (synthetic/synthetic/results/results.csv). Pure Python.
Usage: python -I compare_cloud_json_vs_csv.py [DATA_DIR] [results.csv]

Matching key: (sweep, grid, n, k, gap, s, eps, delta, d, seed). JSON `param` names are mapped to CSV `sweep` names:
n -> n_fixed, gap -> gap_rand, dl -> delta (s, eps, gap_grid, n_prop are the same).
Compared fields: every field present in both, except `sec` (wall-clock time, expected to differ).
Integers and booleans must be equal; floats (Dk) must be equal to 1e-9 relative.
"""
import csv, json, sys, math, hashlib, collections
from pathlib import Path

E = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
ddir = Path(sys.argv[1]) if len(sys.argv) > 1 else E / 'cloud_build' / 'data'
cpath = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / 'synthetic' / 'synthetic' / 'results' / 'results.csv'
NAME = {'n': 'n_fixed', 'gap': 'gap_rand', 'dl': 'delta'}

J = []
for f in ('results.json', 'results_grid.json', 'results_nprop.json'):
    p = ddir / f
    print(f'{p.name}: md5 {hashlib.md5(p.read_bytes()).hexdigest()}')
    J += json.load(open(p, encoding='utf-8'))
print(f'{cpath.name}: md5 {hashlib.md5(cpath.read_bytes()).hexdigest()}')
C = list(csv.DictReader(open(cpath, encoding='utf-8-sig')))
print('rows: json', len(J), '| csv', len(C))

def key_j(r):
    return (NAME.get(r['param'], r['param']), bool(r.get('grid', False)), int(r['n']), int(r['k']), float(r['gap']),
            int(r['s']), float(r['eps']), float(r['delta']), int(r['d']), int(r['seed']))
def key_c(r):
    return (r['sweep'], r['grid'] == 'True', int(r['n']), int(r['k']), float(r['gap']),
            int(r['s']), float(r['eps']), float(r['delta']), int(r['d']), int(r['seed']))

jm = collections.defaultdict(list); cm = collections.defaultdict(list)
for r in J: jm[key_j(r)].append(r)
for r in C: cm[key_c(r)].append(r)
print('distinct keys: json', len(jm), '| csv', len(cm), '| duplicated keys: json',
      sum(len(v) > 1 for v in jm.values()), 'csv', sum(len(v) > 1 for v in cm.values()))
only_j = set(jm) - set(cm); only_c = set(cm) - set(jm)
print('keys only in json:', len(only_j), '| only in csv:', len(only_c))
for k in list(only_j)[:5]: print('   json-only', k)
for k in list(only_c)[:5]: print('   csv-only ', k)

fields = sorted((set(J[0]) | {'grid'}) & set(C[0]) - {'sec'})
INT = {'Q', 'full', 'short', 'Q_stable', 'Q_swing', 'asked', 'nM', 'near_swingers'}
mism = collections.Counter(); examples = []; compared = 0
for k in sorted(set(jm) & set(cm)):
    a, b = jm[k][0], cm[k][0]; compared += 1
    for f in fields:
        if f in ('grid',) or f not in a: continue
        va, vb = a[f], b[f]
        if f == 'correct': ok = bool(va) == (vb == 'True')
        elif f in INT: ok = int(va) == int(float(vb))
        else:
            fa, fb = float(va), float(vb); ok = fa == fb or abs(fa - fb) <= 1e-9 * max(abs(fa), abs(fb))
        if not ok:
            mism[f] += 1
            if len(examples) < 10: examples.append((k, f, va, vb))
print(f'\nrows compared: {compared}  | fields compared per row: {[f for f in fields if f != "grid"]}')
print('mismatching fields:', dict(mism) if mism else 'none')
for e in examples: print('   ', e)
print('per sweep (json rows / csv rows):')
for sw in sorted({k[0] for k in cm}):
    print(f'   {sw:9s} {sum(len(v) for k, v in jm.items() if k[0] == sw):>5} / {sum(len(v) for k, v in cm.items() if k[0] == sw):>5}')
ok = not only_j and not only_c and not mism and len(J) == len(C)
print('\nRESULT:', 'all rows match' if ok else 'DIFFERENCES FOUND')
