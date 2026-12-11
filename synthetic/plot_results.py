"""Make the figure and summary table from results/results.csv.

Usage:
  python3 plot_results.py                 # full results
  python3 plot_results.py --quick         # pilot results
Writes figs/synthetic_results.png and results/summary.csv
"""
import argparse, csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, BOUND, TEXT, TEXT2, GRID = "#257de0", "#f47230", "#8a8a8a", "#191919", "#666666", "#e6e6e6"

def load(path):
    rows = list(csv.DictReader(open(path, newline="")))
    for r in rows:
        for key in ["value", "Q", "full", "short", "Dk", "Q_swing", "Q_stable"]:
            r[key] = float(r[key])
        r["correct"] = r["correct"] == "True"
    return rows

def stats(rows, sweep, rng):
    vals = sorted({r["value"] for r in rows if r["sweep"] == sweep})
    out = []
    for v in vals:
        q = np.array([r["Q"] for r in rows if r["sweep"] == sweep and r["value"] == v])
        f = np.array([r["full"] for r in rows if r["sweep"] == sweep and r["value"] == v])
        ok = sum(r["correct"] for r in rows if r["sweep"] == sweep and r["value"] == v)
        boot = rng.choice(q, (2000, len(q))).mean(1)
        out.append(dict(sweep=sweep, value=v, runs=len(q), correct=ok, meanQ=q.mean(), lo=np.percentile(boot, 2.5),
                        hi=np.percentile(boot, 97.5), medianQ=np.median(q), maxQ=q.max(), mean_full=f.mean(),
                        over_bound=int(np.sum(q > f))))
    return out

def slope(st, xf=np.log):
    x = xf(np.array([p["value"] for p in st])); y = np.log(np.array([p["meanQ"] for p in st]))
    return np.polyfit(x, y, 1)[0]

def style(ax, title, xlabel):
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    ax.set_xlabel(xlabel, fontsize=9, color=TEXT2); ax.set_ylabel("queries (mean)", fontsize=9, color=TEXT2)
    ax.grid(True, which="major", color=GRID, lw=0.6); ax.tick_params(colors=TEXT2, labelsize=8)
    for sp in ax.spines.values(): sp.set_color(GRID)

def logx(ax, st):
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    vals = [p["value"] for p in st]
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.xaxis.set_major_locator(FixedLocator(vals)); ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in vals]))

def series(ax, st, color, label, x=None, bound=True):
    xs = np.array([p["value"] for p in st]) if x is None else x
    m = np.array([p["meanQ"] for p in st]); lo = np.array([p["lo"] for p in st]); hi = np.array([p["hi"] for p in st])
    ax.errorbar(xs, m, yerr=[m - lo, hi - m], color=color, lw=2, marker="o", ms=6, capsize=3, label=label)
    if bound:
        ax.plot(xs, [p["mean_full"] for p in st], color=color, lw=1.2, ls="--", alpha=0.6,
                label="bound (Theorem B)" if label == "measured" else f"bound, {label}")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
    path = os.path.join(HERE, "results", "results_quick.csv" if a.quick else "results.csv")
    rows = load(path); rng = np.random.default_rng(0)
    S = {name: stats(rows, name, rng) for name in ["n_prop", "n_fixed", "s", "eps", "gap_grid", "gap_rand", "delta"]}

    fig, axs = plt.subplots(2, 3, figsize=(15, 9)); fig.patch.set_facecolor("white")

    ax = axs[0, 0]
    series(ax, S["n_prop"], BLUE, "s = 20% of n"); series(ax, S["n_fixed"], ORANGE, "s = 100 fixed", bound=False)
    logx(ax, S["n_prop"])
    style(ax, f"n  (slope {slope(S['n_prop']):+.2f} with s = 20% of n; {slope(S['n_fixed']):+.2f} with s fixed)", "n (candidates)")
    ax.legend(fontsize=8, frameon=False)

    ax = axs[0, 1]
    series(ax, S["s"], BLUE, "measured"); logx(ax, S["s"])
    style(ax, f"s  (slope {slope(S['s']):+.2f}; theory ≈ +1)", "s (unstable candidates)"); ax.legend(fontsize=8, frameon=False)

    ax = axs[0, 2]
    series(ax, S["eps"], BLUE, "measured"); logx(ax, S["eps"])
    style(ax, f"ε  (slope {slope(S['eps']):+.2f}; theory between +1 and +2)", "ε (max swing)"); ax.legend(fontsize=8, frameon=False)

    ax = axs[1, 0]
    series(ax, S["gap_grid"], BLUE, "gaps exactly Δ"); series(ax, S["gap_rand"], ORANGE, "gaps ≥ Δ (random)", bound=False)
    logx(ax, S["gap_grid"] + [p for p in S["gap_rand"] if p["value"] not in [q["value"] for q in S["gap_grid"]]])
    style(ax, f"Δ  (slope {slope(S['gap_grid']):+.2f} exact; {slope(S['gap_rand']):+.2f} random; theory ≈ −2)", "Δ (min gap)")
    ax.legend(fontsize=8, frameon=False)

    ax = axs[1, 1]
    st = S["delta"]; lx = np.log(1/np.array([p["value"] for p in st]))
    series(ax, st, BLUE, "measured", x=lx, bound=False)
    r = np.corrcoef(lx, [p["meanQ"] for p in st])[0, 1]
    style(ax, f"δ  (vs log(1/δ): linear, r = {r:.3f})", "log(1/δ)"); ax.legend(fontsize=8, frameon=False)

    ax = axs[1, 2]; ax.axis("off")
    allp = [p for v in S.values() for p in v]
    runs = sum(p["runs"] for p in allp); over = sum(p["over_bound"] for p in allp)
    uniq = {}
    for r in rows:
        uniq[(r["n"], r["s"], r["eps"], r["gap"], r["grid"], r["delta"], r["seed"])] = r["correct"]
    nu = len(uniq); ok = sum(uniq.values())
    base = [p for p in S["s"] if p["value"] == 100][0]
    nM = float(next(r for r in rows if r["sweep"] == "s")["nM"])
    lines = [
        "Summary",
        f"runs: {runs:,} ({nu:,} unique; the baseline is shared by 4 sweeps)",
        f"top-10 correct: {ok:,} / {nu:,} unique runs ({100*ok/nu:.1f}%)",
        f"runs above the bound: {over}",
        "",
        "Baseline (n=500, k=10, Δ=0.1, s=100, ε=5, δ=1%, d=20)",
        f"mean queries: {base['meanQ']:,.0f}",
        f"ask-everything: {nM:,.0f}  ({100*base['meanQ']/nM:.3f}%)",
        f"bound / measured: {base['mean_full']/base['meanQ']:.1f}×",
        "",
        "dots = mean, bars = 95% bootstrap CI, dashed = bound (Theorem B)",
    ]
    ax.text(0, 1, "\n".join(lines), va="top", fontsize=9, color=TEXT, family="monospace", linespacing=1.6)

    fig.suptitle("Synthetic experiment: queries needed by the algorithm, one parameter varied at a time",
                 fontsize=12, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)
    png = os.path.join(HERE, "figs", "synthetic_results_quick.png" if a.quick else "synthetic_results.png")
    fig.savefig(png, dpi=150, bbox_inches="tight", pad_inches=0.3)

    summ = os.path.join(HERE, "results", "summary_quick.csv" if a.quick else "summary.csv")
    with open(summ, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(allp[0].keys())); w.writeheader(); w.writerows(allp)
    print("saved", png, "and", summ)

if __name__ == "__main__":
    main()