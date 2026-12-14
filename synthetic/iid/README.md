# Synthetic experiment, i.i.d. query model (rerun, 14 Dec 2026)

**Why rerun.** The earlier synthetic run cannot be read as i.i.d. sampling:
(1) it drew versions *without* replacement from a finite population of M = 2^20 − 1 non-base versions, and
(2) UNI-TOPK used the finite-population (deterministic) interval D, which only exists because the number of
unqueried versions is known.

**What changed (everything else identical).**
- Same 4,500 instances: the same seeds, true scores and unstable candidates. `synth.instance` is reused unchanged.
- Queries: each query draws a version T ~ D i.i.d. (with replacement). D is uniform over all m = 2^20 versions, base included,
  so μ_i = E_{T~D}[f_i(T)] is exactly the true score of the old run.
- Intervals for μ_i directly: [o_i − ε, o_i + ε] (A2) ∩ C (no change seen) or ∩ H (Hoeffding), with δ_x = δ / (2 s x (x+1)).
  There is no D interval and no cap on queries per candidate.
- Bound: X ≤ 2 Σ_i N_i, using the same N_C and N_H as before, without the M cap and without the nM cap.

**Results (4,500 runs, 4,200 distinct).**
- 0 wrong top-k.
- 0 runs above the bound. bound/measured ≥ 8.7 in every run; the ratio of means is 18.8–33.2.
- Baseline (n=500, k=10, s=100, ε=5, δ=0.01, Δ_min=0.1): mean 100,254 queries, median 35,986.
  That is 0.019% of the nM = 524,287,500 calls needed to score every version once.
- Log–log slopes of the mean query count:

| varied | slope (i.i.d.) | slope (old, w/o replacement) | dominant term of the bound |
|---|---|---|---|
| s | +1.02 | +1.03 | +1 |
| ε | **+2.09** | +1.90 | +2 |
| Δ, even spacing | **−2.08** (−2.10 on 0.1–0.2) | −1.59 (−2.12 on 0.1–0.2) | −2 |
| Δ_min, random spacing | −1.00 | −0.59 | −2 in Δ ≥ Δ_min |
| n (s = n/5) | +1.24 | +1.24 | +1 |
| n (s = 100) | −0.02 | −0.02 | 0 |
| δ | r = 0.997 vs log(1/δ); paired 98/100, median ratio 1.20 | r = 0.999; 98/100, 1.19 | ∝ log(1/δ) |

- In easy settings the i.i.d. counts match the old ones within 1%. In hard settings (large ε, small Δ) the i.i.d. counts are higher:
  - ×1.9 at ε = 20
  - ×3.2 at Δ = 0.02 with even spacing

  Sampling without replacement plus the D interval had been capping the cost there. That cap is why the old slopes were
  flatter than the theory predicts. Under i.i.d. sampling the slopes match the bound's exponents: ε² and Δ⁻².
- In 135 runs some candidate was queried more than M times. Under i.i.d. sampling a version can repeat; this cannot
  happen without replacement.

Files:
- `unitopk_iid.c`: algorithm
- `synth_iid.py`: driver
- `sweep_iid.py`: all sweeps
- `analyze_iid.py`: produces `analysis_output.txt`
- `make_fig_iid.py`: draws `fig_scaling_iid.png`, with 8 pt labels
- `results_iid.csv` and `results_iid.json`: one row per run

`synth.py`, the original instance generator, is needed as well. Compile with `gcc -O3 -o unitopk_iid unitopk_iid.c -lm`,
then run `python3 sweep_iid.py 100` (about 25 minutes on 2 cores).
