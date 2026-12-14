import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = json.load(open("results_P.json"))
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Liberation Serif","DejaVu Serif"],"mathtext.fontset":"stix",
  "font.size":8,"axes.linewidth":0.6,"xtick.major.width":0.6,"ytick.major.width":0.6,"xtick.major.size":2.5,"ytick.major.size":2.5,
  "axes.edgecolor":"#555555","xtick.color":"#333333","ytick.color":"#333333"})
BLUE, ORANGE, GRAY = "#1f5fbf", "#d9822b", "#6b6b6b"
def mean(rs, k): return np.mean([r[k] for r in rs])
fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.45, 1.85))
# (a) query count and LLM calls across P
Ps = ["h0", "h0.2", "h0.35", "h0.45", "h0.49", "mix"]; lab = ["0", "0.2", "0.35", "0.45", "0.49", "mix"]
x = np.arange(len(Ps)); sub = lambda P: [r for r in R if r["param"] == "P" and r["P"] == P]
a1.plot(x, [mean(sub(P), "full") for P in Ps], "--", color=GRAY, lw=1.0, label="Theorem 2 bound")
a1.plot(x, [mean(sub(P), "Q") for P in Ps], "o-", color=BLUE, lw=1.1, ms=3, label="queries")
a1.plot(x, [mean(sub(P), "llm_calls") for P in Ps], "s-", color=ORANGE, lw=1.1, ms=3, label="LLM calls (cached)")
a1.set_xticks(x); a1.set_xticklabels(lab, fontsize=7); a1.set_xlabel(r"spread $h$ of $q_j$ (product $P$)", fontsize=8, labelpad=1.5)
a1.text(0.03, 0.95, "(a)", transform=a1.transAxes, va="top", fontsize=7.5)
# (b) gap sweep under two non-uniform P
for P, mk, ls, name in [("h0.45", "o", "-", r"$h=0.45$"), ("mix", "^", ":", "mixture")]:
    g = sorted({r["gap"] for r in R if r["param"] == "gap_grid" and r["P"] == P})
    q = [mean([r for r in R if r["param"] == "gap_grid" and r["P"] == P and r["gap"] == v], "Q") for v in g]
    sl = np.polyfit(np.log(g), np.log(q), 1)[0]
    a2.plot(g, q, marker=mk, ls=ls, color=BLUE, lw=1.1, ms=3, label=f"{name}: slope {sl:+.2f}".replace("-", "−"))
g = sorted({r["gap"] for r in R if r["param"] == "gap_grid" and r["P"] == "h0.45"})
a2.plot(g, [mean([r for r in R if r["param"] == "gap_grid" and r["P"] == "h0.45" and r["gap"] == v], "full") for v in g], "--", color=GRAY, lw=1.0)
a2.set_xscale("log"); a2.minorticks_off(); a2.set_xticks(g); a2.set_xticklabels([f"{v:g}" for v in g], fontsize=7)
a2.set_xlabel(r"gap $\Delta$ (even spacing)", fontsize=8, labelpad=1.5)
a2.text(0.03, 0.05, "(b)", transform=a2.transAxes, va="bottom", fontsize=7.5)
a2.legend(loc="upper right", frameon=False, fontsize=6.5, handlelength=1.8)
for ax in (a1, a2):
    ax.set_yscale("log"); ax.tick_params(axis="y", labelsize=7); ax.grid(True, color="#e5e5e5", lw=0.5); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
a1.set_ylabel("count (mean)", fontsize=8, labelpad=1); a1.set_ylim(1.5e4, 1e7)
h, l = a1.get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.0), handlelength=2.0, columnspacing=0.9)
fig.tight_layout(rect=(0, 0, 1, 0.9), pad=0.3, w_pad=0.6)
fig.savefig("fig_nonuniform_P.png", dpi=400); print("ok")
