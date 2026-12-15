import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R=json.load(open("../iid/results_iid.json"))
N=json.load(open("results_noC.json"))
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Liberation Serif","DejaVu Serif"],"mathtext.fontset":"stix",
  "font.size":8,"axes.linewidth":0.6,"xtick.major.width":0.6,"ytick.major.width":0.6,"xtick.major.size":2.5,"ytick.major.size":2.5,
  "axes.edgecolor":"#555555","xtick.color":"#333333","ytick.color":"#333333"})
BLUE,GRAY,ORANGE="#1f5fbf","#6b6b6b","#d9822b"
rng=np.random.default_rng(0)
def ser(p,key):
    xs=sorted({r[key] for r in R if r["param"]==p}); out=[]
    for x in xs:
        q=np.array([r["Q"] for r in R if r["param"]==p and r[key]==x],float)
        f=np.array([r["full"] for r in R if r["param"]==p and r[key]==x],float)
        bs=[rng.choice(q,len(q)).mean() for _ in range(2000)]
        out.append((x,q.mean(),*np.percentile(bs,[2.5,97.5]),f.mean()))
    return np.array(out)
P=[("s","s",r"unstable candidates $s$","(a)"),
   ("eps","eps",r"deviation bound $\varepsilon$","(b)"),
   ("gap_grid","gap",r"gap $\Delta$ (even spacing)","(c)"),
   ("n_prop","n",r"candidates $n$ ($s=n/5$)","(d)")]
fig,axes=plt.subplots(2,2,figsize=(3.45,3.3))
for ax,(p,key,xl,tag) in zip(axes.flat,P):
    a=ser(p,key); x,y,lo,hi,f=a.T
    sl=np.polyfit(np.log(x),np.log(y),1)[0]
    ax.plot(x,f,"--",color=GRAY,lw=1.0,label="Theorem 2 bound (mean)")
    ax.errorbar(x,y,yerr=[y-lo,hi-y],fmt="o-",color=BLUE,lw=1.1,ms=3,capsize=1.5,elinewidth=0.7,label="measured (mean, 95% CI)")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.minorticks_off()
    ax.set_xticks(x); ax.set_xticklabels([("" if (p=="n_prop" and v==800) else f"{v:g}") for v in x],fontsize=7)
    ax.tick_params(axis="y",labelsize=7)
    ax.set_xlabel(xl,fontsize=8,labelpad=1.5)
    ax.text(0.03,0.95,f"{tag} slope {sl:+.2f}".replace("-","\u2212"),transform=ax.transAxes,va="top",fontsize=7.5)
    ax.grid(True,color="#e5e5e5",lw=0.5); ax.set_axisbelow(True)
    for sp in ("top","right"): ax.spines[sp].set_visible(False)
    if p=="gap_grid":
        xs=sorted({r["gap"] for r in N if r["param"]=="gap_grid"}); yn=[];ln=[];hn=[]
        for v in xs:
            q=np.array([r["Q"] for r in N if r["param"]=="gap_grid" and r["gap"]==v],float); bs=[rng.choice(q,len(q)).mean() for _ in range(2000)]
            yn.append(q.mean()); ln.append(np.percentile(bs,2.5)); hn.append(np.percentile(bs,97.5))
        yn,ln,hn=map(np.array,(yn,ln,hn))
        ax.errorbar(xs,yn,yerr=[yn-ln,hn-yn],fmt="s-",color=ORANGE,lw=1.1,ms=2.6,capsize=1.5,elinewidth=0.7,label="without no-change interval")
        hi=np.maximum(hi.max(),hn.max())
    lo_,hi_=min(lo.min(),f.min()),max(np.max(hi),f.max()); ax.set_ylim(lo_/2.5,hi_*4)
for ax in axes[:,0]: ax.set_ylabel("queries",fontsize=8,labelpad=1)
h,l=axes[1,0].get_legend_handles_labels()
order=[1,2,0]
fig.legend([h[i] for i in order],[l[i] for i in order],loc="upper center",ncol=2,frameon=False,fontsize=7,bbox_to_anchor=(0.5,1.0),handlelength=2.0,columnspacing=1.0)
fig.tight_layout(rect=(0,0,1,0.915),pad=0.3,h_pad=0.6,w_pad=0.5)
fig.savefig("fig_scaling_iid_ablation.png",dpi=400)
print("ok")
