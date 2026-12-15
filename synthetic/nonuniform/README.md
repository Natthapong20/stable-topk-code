# Synthetic experiment with a non-uniform version distribution P (14 Dec 2026)

**Purpose.** The analysis covers any distribution P over versions. The first i.i.d. rerun (`../iid`) used only the uniform P.
This experiment checks the theory when P is not uniform.

## Model
- **Versions.** A version is v ∈ {0,1}^20: d = 20 binary irrelevant attributes, |𝒱| = 2^20. Each query draws v ~ P independently.
- **Choices of P:**
  - **Product, spread h.** Attribute j is 1 with probability q_j ~ U(0.5 − h, 0.5 + h), independently across j.
    We use h = 0 (uniform), 0.2, 0.35, 0.45, 0.49. At h = 0.49 some q_j are as low as 0.01 or as high as 0.99.
  - **Mixture ("mix").** With probability 1/2, q_j ~ U(0.05, 0.35); otherwise q_j ~ U(0.65, 0.95). The attributes are
    strongly correlated under this P.
- **Scores.**
  - **True scores and unstable set.** μ and the set of s unstable candidates come from `synth.instance`, with the same seeds as before.
  - **Patterns.** An unstable candidate i gets a "+" pattern A_i: 1–3 attributes, each with a target value.
    With probability 1/2 it also gets a disjoint "−" pattern B_i.
  - **Score function.** f_i(v) = o_i + ε·(1[v matches A_i] − 1[v matches B_i]).
    The probabilities Pr_P[match] are computed exactly, and o_i is set so that E_{v~P}[f_i(v)] = μ_i exactly.
    A stable candidate has f_i ≡ o_i.
- **Algorithm.** The same UNI-TOPK as `../iid/unitopk_iid.c`: D_i = [o_i − ε, o_i + ε] ∩ C or H. It never uses P.
  The bound is 2 Σ_i N_i, with the same N_C and N_H as before.
- **LLM calls with caching.** The LLM is deterministic, so a repeated (candidate, version) pair needs no new call.
  `llm_calls` is the number of distinct (i, v) pairs queried, counted exactly with a hash set.

## Results (3,600 distinct runs, `analysis_output.txt`)
`results_P.json` and `analysis_output.txt` count 4,200 runs. The ε, δ and s sweeps repeat the base setting
for h = 0.45 and for the mixture, so 600 of the runs are repeats with identical results.

- **Overall.** 0 wrong top-k and 0 runs above the bound. bound/queries ≥ 9.5 in every run.
- **Changing P (base setting).** n = 500, k = 10, s = 100, ε = 5, δ = 0.01, Δ_min = 0.1; 100 seeds per P.

| P | mean queries | median | mean LLM calls (cached) | LLM calls / queries | min bound/queries |
|---|---|---|---|---|---|
| uniform (h = 0) | 96,769 | 40,459 | 88,746 | 0.92 | 12.1 |
| h = 0.2 | 102,344 | 39,215 | 83,087 | 0.81 | 11.3 |
| h = 0.35 | 98,908 | 38,493 | 64,041 | 0.65 | 12.5 |
| h = 0.45 | 103,292 | 37,915 | 48,043 | 0.47 | 13.1 |
| h = 0.49 | 99,020 | 37,763 | 38,843 | 0.39 | 12.6 |
| mixture | 99,986 | 36,629 | 39,680 | 0.40 | 13.1 |

  The number of **queries does not depend on P**: every mean lies between 97k and 103k, as the bound predicts.
  The number of **LLM calls falls as P becomes more concentrated**, because repeated versions are cached:
  at h = 0.49 it is 39% of the queries.
  The rarest change probability for an unstable candidate was 3×10⁻⁵, and the answer was still correct.
- **Slopes of the mean query count under non-uniform P:**

| varied | h = 0.45 | mixture | bound exponent |
|---|---|---|---|
| ε | +2.08 | +2.08 | +2 |
| Δ, even spacing | −2.09 | −2.09 | −2 |
| s | +1.03 | +1.04 | +1 |
| δ | r = 0.998 vs log(1/δ) | r = 0.997 | log(1/δ) |

  These match the uniform i.i.d. run: ε +2.09, Δ −2.08, s +1.02.
  The slopes of LLM calls are flatter (ε +1.5, Δ −1.3), because caching saves more when more queries hit the same candidate.

## Files
- `unitopk_attr.c`: simulator. Draws v ~ P, evaluates f_i, runs UNI-TOPK and counts distinct (i, v) pairs.
- `synth_attr.py`: builds P and the patterns, and computes the bound.
- `sweep_attr.py`: runs all sweeps.
- `analyze_attr.py`: produces `analysis_output.txt` and `results_P.csv`.
- `make_fig_P.py`: draws `fig_nonuniform_P.png`.

`synth_attr.py` imports from `../synth.py` and `../iid/synth_iid.py`.

To reproduce:
```
gcc -O3 -o unitopk_attr unitopk_attr.c -lm
python3 sweep_attr.py 100        # about 30 minutes on 2 cores
python3 analyze_attr.py
python3 make_fig_P.py
```
