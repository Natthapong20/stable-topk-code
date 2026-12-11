"""Compare the numbers plotted by make_fig.py from the cloud JSON vs from the Mac results.csv
(fig1/regenerated/from_json/plotted_numbers.json vs from_csv/plotted_numbers.json), and the regenerated PNGs
with the PNG embedded in the draft (fig1/fig_scaling_from_draft.png): size, MD5, and share of differing pixels.
Needs numpy + pillow (installed with matplotlib). Usage: python -I compare_fig_numbers.py
"""
import json, hashlib
from pathlib import Path
import numpy as np
from PIL import Image

F = Path(__file__).resolve().parents[1] / 'fig1'
load = lambda m: json.loads((F / 'regenerated' / f'from_{m}' / 'plotted_numbers.json').read_text())
a = load('json')
for m in ('csv', 'csv_sorted'):
    b = load(m)
    print(f'== plotted numbers: from JSON vs from {m.upper()}')
    allsame = True
    for tag in 'abcd':
        for k in ('label', 'x', 'mean_Q', 'ci_lo_hi', 'mean_bound', 'ylim'):
            same = a[tag][k] == b[tag][k]
            allsame &= same
            if not same:
                print(f'  ({tag}) {k} differs:\n     json {a[tag][k]}\n     {m:4s} {b[tag][k]}')
        print(f"  ({tag}) {a[tag]['label']!r} vs {b[tag]['label']!r}")
    for k in ('x', 'mean_Q', 'mean_bound'):
        print(f'  {k:10s} identical in all 4 panels:', all(a[t][k] == b[t][k] for t in 'abcd'))
    print('  ALL plotted numbers identical (labels, x, means, CIs, bounds, axis limits):', allsame, '\n')

print('== PNG files')
draft = F / 'fig_scaling_from_draft.png'
pngs = {'draft': draft, 'from_json': F / 'regenerated' / 'from_json' / 'fig_scaling.png',
        'from_csv': F / 'regenerated' / 'from_csv' / 'fig_scaling.png',
        'from_csv_sorted': F / 'regenerated' / 'from_csv_sorted' / 'fig_scaling.png'}
imgs = {}
for k, p in pngs.items():
    im = Image.open(p).convert('RGB'); imgs[k] = np.asarray(im).astype(int)
    print(f'  {k:9s} size {im.size}  md5 {hashlib.md5(p.read_bytes()).hexdigest()}')
for x, y in [('from_json', 'from_csv'), ('from_json', 'from_csv_sorted'), ('draft', 'from_json')]:
    if imgs[x].shape == imgs[y].shape:
        diff = np.abs(imgs[x] - imgs[y]).sum(axis=2) > 30
        print(f'  {x} vs {y}: {100*diff.mean():.3f}% of pixels differ')
    else:
        print(f'  {x} vs {y}: different sizes {imgs[x].shape} vs {imgs[y].shape}')

print('\n== draft vs regenerated (from JSON): blue data marks (measured means, markers, CI bars; colour #1f5fbf)')
print('   The draft was rendered on the cloud with a different serif font (Times New Roman is used here), so')
print('   tight_layout places the panels a few pixels differently. Per panel, find the shift (|dx|,|dy| <= 12 px)')
print('   that best overlays the blue marks. (The grey dashed line is not scored: anti-aliased black text has grey')
print('   edge pixels, so a grey colour mask also picks up text, which differs by font.)')
def mask(im, rgb, tol=60):
    return np.abs(im - np.array(rgb)).sum(axis=2) < tol
A, B = mask(imgs['draft'], (31, 95, 191)), mask(imgs['from_json'], (31, 95, 191))
print(f'   blue pixels: draft {A.sum()}, regenerated {B.sum()}')
H, W = A.shape
quads = [(slice(0, H//2), slice(0, W//2)), (slice(0, H//2), slice(W//2, W)),
         (slice(H//2, H), slice(0, W//2)), (slice(H//2, H), slice(W//2, W))]
for tag, (ys, xs) in zip('abcd', quads):
    a, b = A[ys, xs], B[ys, xs]; best = (0, 0, 0)
    for dy in range(-12, 13):
        for dx in range(-12, 13):
            bs = np.roll(np.roll(b, dy, 0), dx, 1); iou = (a & bs).sum() / max(1, (a | bs).sum())
            if iou > best[0]: best = (iou, dx, dy)
    print(f'   panel ({tag}): overlap (IoU) without shift {(a & b).sum()/max(1, (a | b).sum()):.3f}'
          f' -> {best[0]:.3f} after shifting dx={best[1]} dy={best[2]} px')
