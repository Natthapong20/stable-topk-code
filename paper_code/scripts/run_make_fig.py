"""Run the cloud's Fig. 1 script (cloud_build/src/make_fig.py) UNCHANGED on a chosen data source, save the PNG,
and dump the numbers actually plotted (read back from the matplotlib figure, not recomputed).
Needs numpy + matplotlib.  Usage:
  python -I run_make_fig.py json   -> data = cloud_build/data/*.json      output: fig1/regenerated/from_json/
  python -I run_make_fig.py csv    -> data = synthetic/.../results.csv     output: fig1/regenerated/from_csv/
  python -I run_make_fig.py csv_sorted -> same CSV, rows stably sorted by seed  output: fig1/regenerated/from_csv_sorted/
make_fig.py's CSV reader expects a column `param`; results.csv calls it `sweep` (same values for the 4 panels),
so a temporary copy with that one header renamed is passed. Nothing else is changed.
Why csv_sorted: results.csv rows are in completion order (parallel workers), the JSON rows are in seed order.
The bootstrap CI resamples by position with a fixed RNG, so row order changes the CI slightly but not the means.
"""
import csv, json, os, sys, runpy, tempfile, hashlib
from pathlib import Path

E = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
SRC = E / 'cloud_build' / 'src' / 'make_fig.py'
mode = sys.argv[1]
out = E / 'fig1' / 'regenerated' / f'from_{mode}'
out.mkdir(parents=True, exist_ok=True)

if mode == 'json':
    arg = str(E / 'cloud_build' / 'data')
else:
    src_csv = ROOT / 'synthetic' / 'synthetic' / 'results' / 'results.csv'
    tmp = tempfile.NamedTemporaryFile('w', suffix='.csv', delete=False, newline='', encoding='utf-8')
    rd = csv.reader(open(src_csv, encoding='utf-8-sig')); hdr = next(rd)
    body = list(rd)
    if mode == 'csv_sorted':
        body.sort(key=lambda row: int(row[hdr.index('seed')]))      # stable: keeps file order otherwise
    w = csv.writer(tmp); w.writerow(['param' if h == 'sweep' else h for h in hdr]); w.writerows(body); tmp.close()
    arg = tmp.name

print('make_fig.py md5:', hashlib.md5(SRC.read_bytes()).hexdigest())
os.chdir(out)
sys.argv = [str(SRC), arg]
g = runpy.run_path(str(SRC), run_name='__main__')
if mode != 'json': os.unlink(arg)

import matplotlib
fig = g['fig']
nums = {'fonts_used': sorted({t.get_fontname() for ax in fig.axes for t in ax.get_xticklabels() + [ax.xaxis.label]})}
for ax, tag in zip(fig.axes, ['a', 'b', 'c', 'd']):
    label = [t.get_text() for t in ax.texts][0]
    dashed = [l for l in ax.lines if l.get_linestyle() == '--'][0]
    solid = [l for l in ax.lines if l.get_linestyle() == '-' and l.get_marker() == 'o'][0]
    bars = [c for c in ax.collections if isinstance(c, matplotlib.collections.LineCollection)][0]
    ci = [(float(s[0][1]), float(s[1][1])) for s in bars.get_segments()]
    nums[tag] = {'label': label, 'x': [float(v) for v in solid.get_xdata()],
                 'mean_Q': [float(v) for v in solid.get_ydata()],
                 'ci_lo_hi': ci, 'mean_bound': [float(v) for v in dashed.get_ydata()],
                 'ylim': [float(v) for v in ax.get_ylim()]}
(out / 'plotted_numbers.json').write_text(json.dumps(nums, indent=1))
png = out / 'fig_scaling.png'
print('saved', png, 'md5', hashlib.md5(png.read_bytes()).hexdigest())
print('fonts used:', nums['fonts_used'])
for tag in 'abcd':
    d = nums[tag]
    print(f"({tag}) {d['label']!r}  x={d['x']}")
    print(f"     mean Q    : {[round(v, 2) for v in d['mean_Q']]}")
    print(f"     95% CI    : {[(round(a), round(b)) for a, b in d['ci_lo_hi']]}")
    print(f"     mean bound: {[round(v, 2) for v in d['mean_bound']]}")
