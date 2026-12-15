# Ablation: Algorithm 1 without the no-change interval (15 Dec 2026)

`unitopk_iid_ablate.c` is a copy of `../iid/unitopk_iid.c`; compiled with `-DNOC` every candidate uses the Hoeffding
interval from its first answer (LUCB-style). Same instances and seeds as `../iid` (base setting, 100 seeds; even-spacing
gap sweep 0.02-0.2, 100 seeds each). The full algorithm's numbers come from `../iid/results_iid.json`.

Result (`analysis_output.txt`): all 600 no-C runs correct; mean queries x6.6 at the base setting (median paired ratio 12.4)
and x7.4-7.9 across the gap sweep; stable candidates take 80% of the queries without C versus 25-30% with it.

Run: `gcc -O3 -o unitopk_full unitopk_iid_ablate.c -lm; gcc -O3 -DNOC -o unitopk_noC unitopk_iid_ablate.c -lm;`
`python3 sweep_ablate.py` (about 1.5 h on 2 cores), `python3 analyze_ablate.py`, `python3 make_fig_iid_ablation.py`.
