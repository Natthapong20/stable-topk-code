import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os, sys, csv
# Usage: python make_fig.py [DATA_DIR]   (DATA_DIR holds results.json, results_grid.json, results_nprop.json)
#        python make_fig.py path/to/results.csv   (same column names: param, n, s, eps, gap, delta, seed, Q, full)
arg = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
if arg.endswith(".csv"):
    R = []
    for r in csv.DictReader(open(arg, encoding="utf-8-sig")):
        R.append({"param": r["param"], "n": int(float(r["n"])), "s": int(float(r["s"])), "eps": float(r["eps"]),
                  "gap": float(r["gap"]), "Q": float(r["Q"]), "full": float(r["full"])})
else:
    R = []
    for f in ("results.json", "results_grid.json", "results_nprop.json"):
        R += json.load(open(os.path.join(arg, f)))
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Liberation Serif","DejaVu Serif"],"mathtext.fontset":"stix",
  "font.size":7,"axes.linewidth":0.6,"xtick.major.width":0.6,"ytick.major.width":0.6,"xtick.major.size":2.5,"ytick.major.size":2.5,
  "axes.edgecolor":"#555555","xtick.color":"#333333","ytick.color":"#333333"})
BLUE,GRAY="#1f5fbf","#6b6b6b"
rng=np.random.default_rng(0)
def ser(p,key):
    xs=sorted({r[key] for r in R if r["param"]==p}); out=[]
    for x in xs:
        q=np.array([r["Q"] for r in R if r["param"]==p and r[key]==x],float)
        f=np.array([r["full"] for r in R if r["param"]==p and r[key]==x],float)
        bs=[rng.choice(q,len(q)).mean() for _ in range(2000)]
        out.append((x,q.mean(),*np.percentile(bs,[2.5,97.5]),f.mean()))
    return np.array(out)
P=[("s","s",r"number of unstable candidates $s$","(a)"),
   ("eps","eps",r"deviation bound $\varepsilon$","(b)"),
   ("gap_grid","gap",r"gap $\Delta$ (evenly spaced scores)","(c)"),
   ("n_prop","n",r"number of candidates $n$ ($s=n/5$)","(d)")]
fig,axes=plt.subplots(2,2,figsize=(3.45,3.05))
for ax,(p,key,xl,tag) in zip(axes.flat,P):
    a=ser(p,key); x,y,lo,hi,f=a.T
    sl=np.polyfit(np.log(x),np.log(y),1)[0]
    ax.plot(x,f,"--",color=GRAY,lw=1.0,label="Theorem 2 bound (mean)")
    ax.errorbar(x,y,yerr=[y-lo,hi-y],fmt="o-",color=BLUE,lw=1.1,ms=3,capsize=1.5,elinewidth=0.7,label="measured (mean, 95% CI)")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.minorticks_off()
    ax.set_xticks(x); ax.set_xticklabels([f"{v:g}" for v in x],fontsize=6)
    ax.tick_params(axis="y",labelsize=6)
    ax.set_xlabel(xl,fontsize=7,labelpad=1.5)
    ax.text(0.03,0.95,f"{tag} slope {sl:+.2f}",transform=ax.transAxes,va="top",fontsize=6.5)
    ax.grid(True,color="#e5e5e5",lw=0.5); ax.set_axisbelow(True)
    for sp in ("top","right"): ax.spines[sp].set_visible(False)
    lo_,hi_=min(lo.min(),f.min()),max(hi.max(),f.max()); ax.set_ylim(lo_/2.5,hi_*4)
for ax in axes[:,0]: ax.set_ylabel("queries",fontsize=7,labelpad=1)
h,l=axes[0,0].get_legend_handles_labels()
fig.legend(h[::-1],l[::-1],loc="upper center",ncol=2,frameon=False,fontsize=6.5,bbox_to_anchor=(0.5,1.0),handlelength=2.2,columnspacing=1.2)
fig.tight_layout(rect=(0,0,1,0.95),pad=0.3,h_pad=0.6,w_pad=0.5)
fig.savefig("fig_scaling.png",dpi=400)
print("ok")
