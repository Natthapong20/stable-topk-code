# Algorithm 1 on the real d = 3 LLM scores (15 Dec 2026)

Data: `data_real_d3/d3_main_n300_vary_T.csv` (300 resumes x 8 versions, Llama 3.1 8B, temperature 0, fixed seed).
Setting: P uniform on the 8 versions, every query draws a version independently; s = 57 and eps = 42 are computed from
the data (unstable resumes and largest deviation), delta = 0.01; k in {18, 19, 20, 24, 25}, the k <= 30 with a strict gap
Delta > 0 at the cut. 100 seeds per k. The true top-k (by the mean over the 8 versions) is known, so correctness is checked.
LLM calls with caching = distinct (resume, version) pairs drawn other than the submitted version, whose score o_i is known;
exhaustive scoring costs 300 x 7 = 2,100 calls. `-DNOC` builds the ablation without the no-change interval.

| k | Delta | correct (full / no-C) | mean queries full | mean queries no-C | mean LLM calls full | mean LLM calls no-C |
|---|---|---|---|---|---|---|
| 18 | 1.25 | 100 / 100 | 258,785 | 4,278,529 | 1,028 | 1,029 |
| 19 | 1.25 | 100 / 100 | 663,892 | 1,383,649 | 1,028 | 1,029 |
| 20 | 4.50 | 100 / 100 | 60,128 | 534,947 | 1,028 | 1,029 |
| 24 | 1.75 | 100 / 100 | 158,620 | 3,749,232 | 1,029 | 1,029 |
| 25 | 1.25 | 100 / 100 | 584,365 | 19,512,391 | 1,562 | 1,611 |

Why the calls are about 7 x (number of resumes touched): with eps = 42, a resume whose base score is more than 42 points
below the cut is never queried (153 resumes for k <= 24, 69 for k = 25); a resume that is queried has only 8 versions,
so after a few draws all of them are cached and further queries cost no LLM call.

Run in this folder: `gcc -O3 -o unitopk_real unitopk_real.c -lm; gcc -O3 -DNOC -o unitopk_real_noC unitopk_real.c -lm;`
`python3 run_real.py` (reads `../data_real_d3/d3_main_n300_vary_T.csv` and uses 100 seeds; another CSV and seed count can be
given as `python3 run_real.py path/to/d3_main_n300_vary_T.csv 100`). It writes results_real.json; about 1 hour in one process.
