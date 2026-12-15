# Stable top-k selection of LLM-scored candidates (UNI-TOPK)

## Files used in the paper (Dec 2026 version)

| Part of the paper | Files |
|---|---|
| Section III and Table I: instability of the LLM scores | `paper_code/instability_stats_d3.py` with `data_real_d3/d3_main_n300_vary_T.csv` |
| Section VI: Lemmas 1–2 and Theorems 1–2 (numeric checks of the analysis) | `paper_code/scripts/check_theorem2_iid.py` |
| Section VII-A and Table II: synthetic experiment, i.i.d. queries | `synthetic/iid/` |
| Section VII-A, ablation: Algorithm 1 without the no-change interval C_i | `synthetic/ablation/` |
| Fig. 1 | `synthetic/ablation/fig_scaling_iid_ablation.png`, drawn by `synthetic/ablation/make_fig_iid_ablation.py` from `synthetic/iid/results_iid.json` and `synthetic/ablation/results_noC.json`. It is `synthetic/iid/fig_scaling_iid.png` with the ablation added to panel (c) |
| Section VII-B and Fig. 2: synthetic experiment, non-uniform version distribution P | `synthetic/nonuniform/` |
| Section VII-C and Table III: Algorithm 1 on the real d = 3 scores | `real_d3/` with `data_real_d3/d3_main_n300_vary_T.csv` |

All other files are earlier versions and are not used in the current paper:
- **`synthetic/` (top level):** the first synthetic experiment, which sampled versions without replacement. Its `synthetic/synth.py` is still needed, because `iid/` and `nonuniform/` import its instance generator.
- **`algorithm/old_cert_topk/`:** the CERT-TOPK algorithm.
- **`algorithm/uni_topk.py`:** a finite-population implementation of UNI-TOPK.
- **`paper_code/table1_rerun.py`, `paper_code/make_fig.py` and the rest of `paper_code/scripts/`:** checks written for earlier drafts. This includes `check_math_numeric.py`, which checks the earlier version of the analysis, the one with the cap of M versions per candidate.

**Reproducibility.** The `iid/` and `nonuniform/` sweeps were re-run on Windows with Python 3.11, numpy 2.4.6 and
gcc 16.2. Q, correct and full matched the stored results in **8,699 of 8,700 runs**: 4,499 of 4,500 for i.i.d. and
4,200 of 4,200 for non-uniform P.
- **The one difference:** i.i.d., `n_prop`, n = 400, seed 240.
  - On that machine the instance-generation step (`synth.instance`, which uses numpy's random generator) produced a different instance for this seed, probably because of the different numpy version.
  - The original sampling-without-replacement program also differs from the macOS result for this seed only, which points to the instance and not to the C code.
  - Both versions of the run returned the correct top-k and stayed under the bound.
- **Ablation and real data (re-run on 15 Dec 2026, same machine):**
  - The 600 runs without C_i matched `synthetic/ablation/results_noC.json` in Q, correct, Q_stable, Q_swing and full.
  - `real_d3/run_real.py` gave a byte-identical `results_real.json`.
- **Recommendation:** use **numpy ≥ 2.5** to reproduce every run exactly.

## About the project

Code, data and experiment results for a research project on choosing the top-k job candidates when a large
language model (LLM) does the scoring.

**The problem.** An LLM's score for a resume can change when an attribute that should not matter changes, such
as the first name, a hobby line, or the city. With d such attributes, every resume has 2^d versions. A
candidate's *true score* is the mean LLM score over all of its versions. The goal is to return the k candidates
with the highest true scores while making as few LLM calls as possible.

**The algorithm.** UNI-TOPK works under two assumptions:
- **A1:** at most s candidates are unstable.
- **A2:** every version stays within ±ε of the candidate's base score.

UNI-TOPK keeps an interval for each candidate and only queries the two candidates that decide the cut. It
returns the correct top-k with probability at least 1 − δ. Its query bound does not grow with d, except through
the cap of M = 2^d − 1 versions per candidate.

**The experiments.**
- **Real data (d = 3):** 300 resumes, each scored by Llama 3.1 8B in all 8 versions (2,400 LLM calls).
  - **Algorithm 1 on these scores (`real_d3/`):** 5 values of k × 100 seeds, with and without the no-change interval, 1,000 runs.
- **Synthetic data (d = 20):**
  - **I.i.d. queries (`synthetic/iid/`):** 4,500 runs, of which 4,200 are distinct.
  - **Ablation without the no-change interval (`synthetic/ablation/`):** 600 runs on the same instances as `synthetic/iid/`.
  - **Non-uniform version distribution P (`synthetic/nonuniform/`):** 4,200 runs, of which 3,600 are distinct.
  - **Earlier experiment:** sampling without replacement, 4,500 runs.

Some comments and the per-folder notes (`synthetic/README.md`, `data_real_d3/d3_summary.md`,
`algorithm/old_cert_topk/results_d3_real/summary_th.md`) are written in Thai.

## Repository layout

| Folder | Contents |
|---|---|
| `data_real_d3/` | Real-data experiment with d = 3: the scripts that sampled the resumes and called the LLM, all their outputs, and the console log of the main run |
| `algorithm/` | Reference Python implementation of UNI-TOPK (`uni_topk.py`) |
| `algorithm/old_cert_topk/` | CERT-TOPK, the deterministic predecessor of UNI-TOPK, and its results on the real data (`results_d3_real/`) |
| `synthetic/iid/` | Synthetic experiment with i.i.d. queries (used in the paper): C program, driver, sweep, analysis, figure and results |
| `synthetic/ablation/` | Ablation on the i.i.d. instances (used in the paper): the C program of `iid/` with a switch that turns off the no-change interval, sweep, analysis, Fig. 1 and results |
| `synthetic/nonuniform/` | Synthetic experiment with a non-uniform version distribution P (used in the paper): C program, driver, sweep, analysis, figure and results |
| `real_d3/` | Algorithm 1 and its ablation on the real d = 3 scores of `data_real_d3/` (used in the paper): C program, driver, log and results |
| `synthetic/` | Earlier synthetic experiment with d = 20, sampling without replacement: generator (`synth.py`, also used by `iid/` and `nonuniform/`), C implementation, sweep runner, plots, results, and one example dataset |
| `paper_code/` | `instability_stats_d3.py` (Section III and Table I of the current paper), plus scripts that reproduce or check numbers of earlier drafts |

### `data_real_d3/`

| File | What it is |
|---|---|
| `exp_d3_vary_T.py`, `exp_d3_vary_T_v2.py` | Experiment scripts. They have four subcommands: `count`, `pilot`, `run` and `analyze` |
| `d3_position_counts.csv` | Output of `count`: eligible candidates per primary keyword and experience bin |
| `d3_sample_pool.csv` | The 300 sampled resumes: dataset IDs, experience bin, CV hash, and the two values used for each attribute |
| `d3_pilot_prompt_compare.csv` | Output of `pilot`: old and new prompts on 30 resumes, plus repeated calls to check determinism |
| `d3_main_n300_vary_T.csv` | Output of `run`: 300 resumes × 8 versions = 2,400 scores, with the LLM's reasoning text, model name, temperature 0 and seed 42 |
| `d3_per_resume_summary.csv`, `d3_summary.md` | Output of `analyze`: per-resume score ranges and a written summary (Thai) |
| `run_log.txt` | Console output of the `run` step that produced `d3_main_n300_vary_T.csv`. The original first line, a Python `NotOpenSSLWarning` from urllib3 that contained a local file path, was removed from this copy, so the file now starts with the warning's second line `warnings.warn(` |

**How `exp_d3_vary_T.py` and `exp_d3_vary_T_v2.py` differ.**
- Lines 1–532 are identical. These include `count`, `pilot` and `run`, so the sampling, the prompts and the LLM calls are the same in both versions.
- `v2` only extends `analyze`, adding three sections to the summary:
  - **7.** How many queries per candidate are needed to detect an unstable candidate.
  - **8.** IN / OUT / AMBIG counts from the true score ranges, compared with base scores only.
  - **9.** Band sizes when ε is used without queries, and whether the top-k changes when one version is applied to everyone.
- `v2` also falls back to plain text when the `tabulate` package is missing.

**Which script produced `d3_main_n300_vary_T.csv`.**
- `run_log.txt` is the console output of the `run` subcommand. It loads the existing pool of 300 resumes, makes 2,400 calls, and ends with `Saved: d3_main_n300_vary_T.csv (2400 rows, valid 2400)`.
- The log does not record which script file was run. Because `run` is identical in the two versions, either one produces the same CSV.
- `d3_summary.md` contains sections 7–9, so the summary was written by `exp_d3_vary_T_v2.py analyze`.

**Running it.** The experiment needs:
- [Ollama](https://ollama.com) serving `llama3.1:8b` at `http://localhost:11434`
- the Hugging Face dataset `lang-uk/recruitment-dataset-candidate-profiles-english`, which is the English part of the Djinni recruitment dataset
- the Python packages `datasets`, `pandas`, `requests`, `tqdm` and `scipy`; `tabulate` is optional

```bash
pip install datasets pandas requests tqdm scipy tabulate
cd data_real_d3
python exp_d3_vary_T_v2.py count            # 1) candidate counts (no LLM)
python exp_d3_vary_T_v2.py pilot            # 2) prompt pilot, about 90 calls
python exp_d3_vary_T_v2.py run              # 3) 2,400 calls; can be stopped and resumed
python exp_d3_vary_T_v2.py analyze          # 4) summary; add --tau 2 to count |change| > 2 as a change
```

Each subcommand writes its output next to the script. `run` reuses an existing `d3_sample_pool.csv`.

The resume texts are not stored here. The CSVs keep only dataset IDs, CV hashes, attribute values, scores and the
LLM's reasoning. The first names are the attribute values that were swapped into the resumes.

### `algorithm/`

- **`uni_topk.py`:** reference implementation of UNI-TOPK. It needs numpy. Setting `delta=0` gives the deterministic interval only, which is CERT-TOPK, and `gamma` relaxes the stopping rule. Example on the real data, run from the repository root:

  ```python
  import sys, random, csv, collections
  sys.path.insert(0, 'algorithm')
  from uni_topk import TableCand, uni_topk
  g = collections.defaultdict(dict)
  for r in csv.DictReader(open('data_real_d3/d3_main_n300_vary_T.csv', encoding='utf-8-sig')):
      g[r['base_resume_id']][int(r['T_mask'])] = int(r['score'])
  cands = [TableCand(v[0], [v[t] for t in range(1, 8)]) for v in g.values()]
  K, Q = uni_topk(cands, k=20, eps=42, delta=0.01, s=57, rng=random.Random(0))
  print(Q)   # 869 queries out of n*M = 2,100
  ```

- **`old_cert_topk/`:** the deterministic CERT-TOPK algorithm that came before UNI-TOPK. Both scripts are pure Python:

  ```bash
  python algorithm/old_cert_topk/cert_topk_d3_real_2026-11-06.py --selftest
  python algorithm/old_cert_topk/cert_topk_d3_real_2026-11-06.py --d3 data_real_d3/d3_main_n300_vary_T.csv --out results_d3_real
  python algorithm/old_cert_topk/cert_topk_rerun.py data_real_d3/d3_main_n300_vary_T.csv
  ```

  The second command writes a new `results_d3_real/` folder in the current directory. It is listed in `.gitignore`, so it does not overwrite the stored results.
- **`old_cert_topk/results_d3_real/`:** stored output of `cert_topk_d3_real_2026-11-06.py` on the real data (6 Nov 2026). It contains `rows.json`, `run.log`, `selftest.log`, and `summary_th.md` (Thai). The paths written inside `summary_th.md` refer to the original project folders, not to this repository.

### `synthetic/iid/` and `synthetic/nonuniform/` (used in the paper)

Each folder has its own `README.md`, which describes the model, the results and the files. Both reuse the instances
of `synthetic/synth.py`: the same seeds, true scores and unstable candidates.

```bash
cd synthetic/iid
gcc -O3 -o unitopk_iid unitopk_iid.c -lm      # Windows: produces unitopk_iid.exe, which the driver also finds
python sweep_iid.py 100 my_results_iid.json    # 4,500 runs, about 30 min on 2 cores

cd ../nonuniform
gcc -O3 -o unitopk_attr unitopk_attr.c -lm
python sweep_attr.py 100 my_results_P.json     # 4,200 runs, about 45 min on 2 cores
```

Give the sweeps a new output name, as above, so that the stored `results_iid.json` and `results_P.json` are kept.

The other scripts overwrite stored files:
- `make_fig_iid.py` and `make_fig_P.py` overwrite the stored figures.
- `analyze_attr.py` overwrites `results_P.csv`.

To analyse the i.i.d. run inside this repository, use `analyze_iid_standalone.py`. It writes no files; it only prints to the screen.

```bash
cd synthetic/iid
python analyze_iid_standalone.py               # optional argument: path to the earlier run's CSV
```

It reads `results_iid.json` and, for the comparison columns (mean Q of the earlier run and the i.i.d./old ratio),
the earlier without-replacement run from `../results/results.csv`. Its numbers are identical to the stored
`analysis_output.txt`; this was checked on 14 Dec 2026. The original `analyze_iid.py` is kept for the record but
does not run here, because it expects the earlier run as `../results.json`, `../results_grid.json` and
`../results_nprop.json`, which are not in this repository.

### `synthetic/ablation/` (used in the paper)

This ablation measures what the no-change interval C_i saves.
- **The program.** `unitopk_iid_ablate.c` is `synthetic/iid/unitopk_iid.c` with one switch. Compiled with `-DNOC`, it
  skips C_i, so every candidate uses the Hoeffding interval H_i from its first answer, as in LUCB. Everything else is
  unchanged: δ_x, the box o_i ± ε, the choice of the pair and the stopping rule. The only other change is a higher
  query cap (4×10¹⁰ instead of 4×10⁹), which no run reaches. Compiled without `-DNOC`, it gives the same results as
  `unitopk_iid.c` on all 600 instances (checked 15 Dec 2026).
- **The runs.** Only the version without C_i is run: the base setting (100 seeds) and the even-spacing gap sweep
  (Δ = 0.02–0.2, 100 seeds each), on the same instances and seeds as `synthetic/iid/`. The numbers of the full
  algorithm come from `../iid/results_iid.json`.
- **Result.** All 600 runs return the true top-k. Without C_i the mean query count is 6.6 times higher at the base
  setting (median over paired seeds 12.4) and 7.4–7.9 times higher across the gap sweep. Stable candidates take about 80%
  of the queries without C_i, against 25–30% with it. Details are in `synthetic/ablation/README.md` and `analysis_output.txt`.

Run the scripts from `synthetic/ablation/`, because they read and write files in the current folder:

```bash
cd synthetic/ablation
gcc -O3 -o unitopk_full unitopk_iid_ablate.c -lm         # Algorithm 1 (Windows: unitopk_full.exe)
gcc -O3 -DNOC -o unitopk_noC unitopk_iid_ablate.c -lm    # without the no-change interval
python ablate.py                                         # quick check: base setting, seed 0, both programs
python sweep_ablate.py                                   # 600 runs, about 1.5 h on 2 cores; overwrites results_noC.json
python analyze_ablate.py                                 # prints the table in analysis_output.txt; overwrites ablation_summary.json
python make_fig_iid_ablation.py                          # Fig. 1; overwrites fig_scaling_iid_ablation.png
```

- **Imports.** `ablate.py` takes its instances from `../iid/synth_iid.py`, which in turn imports `../synth.py`.
- **Stored files.** The last three scripts overwrite the stored files. To keep them, work in a copy of the repository
  or restore them afterwards with `git checkout -- synthetic/ablation`.
- **Comparing a re-run.** `results_noC.json` also stores each run's time (`sec`), so a re-run never matches it byte
  for byte. Compare the other fields instead.

### `real_d3/` (used in the paper)

This folder runs Algorithm 1 on the 2,400 real scores in `data_real_d3/d3_main_n300_vary_T.csv`.
- **Setting.**
  - P is uniform on the 8 versions, and every query draws a version independently.
  - s = 57 and ε = 42 are computed from the data: the number of unstable resumes and the largest deviation from the base score.
  - δ = 0.01.
  - k takes the five values k ≤ 30 with a strict gap at the cut: 18, 19, 20, 24 and 25.
  - Each k is run with 100 seeds, once with the full algorithm and once without C_i (`-DNOC`, as in `synthetic/ablation/`).
- **Correctness.** The true top-k is known from the 8 scores of every resume, so each run is checked.
- **LLM calls.** `llm_calls` is the number of distinct (resume, version) pairs drawn, not counting the base version,
  whose score is already known. Exhaustive scoring costs 300 × 7 = 2,100 calls.
- **Result.** All 1,000 runs return the true top-k, with 1,028–1,562 LLM calls on average. Without C_i the LLM calls
  barely change, but the query count rises by a factor of 2 to 33. The per-k table is in `real_d3/README.md`.

```bash
cd real_d3
gcc -O3 -o unitopk_real unitopk_real.c -lm               # Algorithm 1 (Windows: unitopk_real.exe)
gcc -O3 -DNOC -o unitopk_real_noC unitopk_real.c -lm     # without the no-change interval
python run_real.py                                       # 1,000 runs, about 1 h in one process; overwrites results_real.json
```

- **Input.** `run_real.py` reads `../data_real_d3/d3_main_n300_vary_T.csv` by default. Another CSV and the number
  of seeds can be given as `python run_real.py path/to/file.csv 100`.
- **Packages.** It needs numpy and pandas.
- **Output.** It prints the lines stored in `real.log` and writes `results_real.json`. A re-run on Windows on
  15 Dec 2026 gave a byte-identical `results_real.json` (MD5 `13136a9f9c69d83a7addcd033fe4968b`), so after a re-run
  `git status` shows no change.

### `synthetic/` (earlier experiment, sampling without replacement)

The parameters are swept one at a time from a baseline of n = 500, k = 10, Δ = 0.1, s = 100, ε = 5,
δ = 0.01 and d = 20. Details are in `synthetic/README.md` (Thai).

| File | What it is |
|---|---|
| `synth.py` | Builds one synthetic instance from a seed, runs the C binary, and computes the Theorem 2 bound (`full`) |
| `unitopk.c` | The algorithm in C. It uses its own SplitMix64 random generator, so the C program gives the same output for the same input on every platform. The instances themselves come from numpy, which can differ for a rare seed between numpy versions (see Reproducibility at the top) |
| `run_sweeps.py` | Runs every sweep (100 seeds per point, 300 for n with s = n/5) and writes `results/results.csv`. Runs that are already done are skipped |
| `plot_results.py` | Writes `figs/synthetic_results.png` and `results/summary.csv` |
| `export_dataset.py` | Writes the synthetic instances as CSV (one row per candidate) |
| `results/results.csv` | 4,500 runs, of which 4,200 are distinct, because four sweeps share the baseline. MD5 `aa56811f3602f47e516784d0d2eb5b92` |
| `results/summary.csv` | One row per sweep point |
| `datasets/example_baseline_seed0.csv` | One example instance: the baseline with seed 0, 500 rows |
| `VERSIONS.txt` | Software versions of the original run (macOS) |

Compile the C code first. On Windows, `synth.py` looks for `unitopk.exe`:

```bash
cd synthetic
cc -O2 -o unitopk unitopk.c -lm              # macOS / Linux
gcc -O2 -o unitopk.exe unitopk.c -lm         # Windows (e.g. MinGW)
pip install numpy matplotlib
python synth.py seed=1                       # one run; should print 'correct': True
python run_sweeps.py --quick                 # pilot: 3 seeds per point
python run_sweeps.py                         # full: 4,500 runs (about 8 min on 2 cores)
python plot_results.py
```

**The full synthetic datasets are not in the repository.** They total about 180 MB and are listed in
`.gitignore`. Rebuild them with:

```bash
cd synthetic
python export_dataset.py                     # example file only
python export_dataset.py --all               # every instance, one CSV per sweep (~180 MB)
python export_dataset.py --sweep s eps       # only some sweeps
```

The instances are rebuilt from their seeds with the same code the experiment used. With the same numpy version
they match `results/results.csv` run for run. With another numpy version a rare seed can give a different instance
(see Reproducibility at the top).

Checked on Windows with numpy 2.4.6:
- **11 Dec 2026:** rebuilding the `s` sweep gave a file byte-identical to the original `datasets/s.csv` from macOS.
- **11 Dec 2026:** a Windows build of `unitopk.c` reproduced Q and the bound of the macOS runs for baseline seeds 0–2.
- **14 Dec 2026:** for `n_prop`, n = 400, seed 240, the instance differs and Q differs (62,130 here against 55,326 on macOS). The neighbouring seeds 239 and 241 match.

### `paper_code/`

| File | What it is | How to run, from the repository root |
|---|---|---|
| `instability_stats_d3.py` | **Used in the current paper.** Section III and Table I: number of unstable resumes, distribution of the largest change, ε, ties and distinct values of the mean score, and the k with a strict gap at the cut. Needs pandas | `python paper_code/instability_stats_d3.py` (reads `data_real_d3/d3_main_n300_vary_T.csv` by default) |
| `table1_rerun.py` | Independent pure-Python re-run of Table I (real data), written from the paper's Algorithm 1. It matches every digit for seeds 0–29 and counts how often the probabilistic intervals tighten the deterministic one (0 times at d = 3) | `python paper_code/table1_rerun.py data_real_d3/d3_main_n300_vary_T.csv` (about 20 min, including a 2,000-run stability check) |
| `make_fig.py` | Draws Fig. 1 (`fig_scaling.png`, written to the current folder). Needs numpy and matplotlib. Input is either a folder holding the cloud run's JSON files (not included here) or a CSV with a `param` column | see below |
| `scripts/check_theorem2_iid.py` | **Used in the current paper.** Section VI: numeric checks of the analysis with independent draws from P and no cap M. It covers the union bound of Theorem 1, N_H ≥ N_C, the elementary fact and step (ii) in the proof of Theorem 2, and the example after Theorem 2 (bound (7) = 4,235,850; exhaustive scoring at d = 60 ≈ 3.5×10²⁰). It prints `ALL PASS` when every check holds. Pure Python | `python paper_code/scripts/check_theorem2_iid.py` (about 1 minute) |
| `scripts/check_math_numeric.py` | Numeric checks of the **earlier** version of the analysis, the one with the cap of M versions per candidate: union bound, N_C / N_H, the Theorem 2 example, the O-form, and the M = 7 containment. Not used in the current paper | `python paper_code/scripts/check_math_numeric.py` |
| `scripts/check_real_data.py` | Real-data numbers quoted in the paper | `python paper_code/scripts/check_real_data.py data_real_d3/d3_main_n300_vary_T.csv` |
| `scripts/check_synthetic.py` | Synthetic numbers quoted in the paper: counts, means, bound ratios, slopes, δ | `python paper_code/scripts/check_synthetic.py synthetic/results/results.csv` |
| `scripts/check_fig1_data.py` | The means, mean bounds and slopes plotted in Fig. 1 | `python paper_code/scripts/check_fig1_data.py synthetic/results/results.csv` |
| `scripts/extract_docx_text.py` | Extracts the text, including equations, from a .docx file | `python paper_code/scripts/extract_docx_text.py draft.docx out.txt` |
| `scripts/make_v4.py`, `compare_cloud_json_vs_csv.py`, `run_make_fig.py`, `compare_fig_numbers.py` | Checks on the paper drafts and on the cloud build | Kept as a record. Their default paths assume the original project layout and need files that are not in this repository: the .docx drafts and the cloud JSON results |

To draw Fig. 1 from `synthetic/results/results.csv`:
- Rename the `sweep` column to `param`.
- Sort the rows by seed. This gives the same row order as the cloud JSON files, so the bootstrap confidence intervals come out identical.
- With these two steps the output PNG is byte-identical to the one drawn from the cloud data, apart from fonts on other machines.

```bash
python -c "import csv;r=list(csv.reader(open('synthetic/results/results.csv')));h=r[0];h[h.index('sweep')]='param';b=sorted(r[1:],key=lambda x:int(x[h.index('seed')]));csv.writer(open('results_param.csv','w',newline='')).writerows([h]+b)"
python paper_code/make_fig.py results_param.csv
```

## Requirements

- Python 3.9 or later. The real-data run used Python 3.9 on macOS, the synthetic run Python 3.15 on macOS, and the checks were run with Python 3.11 on Windows.
- Pure Python, no packages needed:
  - `algorithm/old_cert_topk/*`
  - `paper_code/table1_rerun.py`
  - `paper_code/scripts/check_*.py`
- numpy (version 2.5 or later to reproduce every synthetic run exactly):
  - `algorithm/uni_topk.py`
  - `synthetic/*.py`
  - `synthetic/iid/*.py`
  - `synthetic/ablation/*.py`
  - `synthetic/nonuniform/*.py`
- numpy and matplotlib:
  - `synthetic/plot_results.py`
  - `synthetic/iid/make_fig_iid.py`
  - `synthetic/ablation/make_fig_iid_ablation.py`
  - `synthetic/nonuniform/make_fig_P.py`
  - `paper_code/make_fig.py`
- pandas:
  - `paper_code/instability_stats_d3.py`
  - `real_d3/run_real.py`, which also needs numpy
- A C compiler for:
  - `synthetic/unitopk.c`
  - `synthetic/iid/unitopk_iid.c`
  - `synthetic/ablation/unitopk_iid_ablate.c`
  - `synthetic/nonuniform/unitopk_attr.c`
  - `real_d3/unitopk_real.c`
- Ollama and the packages listed above, only for re-running the LLM experiment in `data_real_d3/`.

## Data source

The resumes come from the Djinni recruitment dataset: the English candidate profiles published on Hugging Face as
`lang-uk/recruitment-dataset-candidate-profiles-english`, under the MIT license. This repository stores only IDs and
hashes of those resumes, not their text.
