import json, sys, numpy as np, csv
res = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results_P.json"))
print(f"runs {len(res)}  wrong {sum(not r['correct'] for r in res)}  above bound {sum(r['Q'] > r['full'] for r in res)}  "
      f"min bound/Q {min(r['full']/r['Q'] for r in res):.2f}")
def grp(rs, key): 
    out = {}
    for r in rs: out.setdefault(r[key], []).append(r)
    return out
def slope(xs, ys): return np.polyfit(np.log(xs), np.log(ys), 1)[0]
print("\n== P sweep (base n=500 k=10 s=100 eps=5 delta=0.01 gap=0.1) ==")
print(f"{'P':8}{'runs':>5}{'wrong':>6}{'meanQ':>10}{'medQ':>9}{'meanLLM':>10}{'LLM/Q':>7}{'bound/Q min':>12}{'ratio means':>12}{'p_chg min':>11}")
for P, rs in grp([r for r in res if r['param'] == 'P'], 'P').items():
    Q = np.array([r['Q'] for r in rs]); C = np.array([r['llm_calls'] for r in rs]); F = np.array([r['full'] for r in rs])
    print(f"{P:8}{len(rs):>5}{sum(not r['correct'] for r in rs):>6}{Q.mean():>10.0f}{np.median(Q):>9.0f}{C.mean():>10.0f}{C.sum()/Q.sum():>7.2f}"
          f"{(F/Q).min():>12.2f}{F.mean()/Q.mean():>12.1f}{min(r['p_change_min'] for r in rs):>11.1e}")
for P in ["h0.45", "mix"]:
    print(f"\n== sweeps under P = {P} ==")
    sub = [r for r in res if r['P'] == P and r['param'] != 'P']
    for p, key in [("eps", "eps"), ("gap_grid", "gap"), ("s", "s"), ("dl", "delta")]:
        g = grp([r for r in sub if r['param'] == p], key); xs = sorted(g)
        mq = [np.mean([r['Q'] for r in g[x]]) for x in xs]; mc = [np.mean([r['llm_calls'] for r in g[x]]) for x in xs]
        bq = [min(r['full']/r['Q'] for r in g[x]) for x in xs]; wr = sum(not r['correct'] for x in xs for r in g[x])
        line = "  ".join(f"{x}:{q:.0f}" for x, q in zip(xs, mq))
        if p == "dl":
            print(f"{p:9} wrong {wr}  mean Q {line}  r vs log(1/delta) = {np.corrcoef(np.log(1/np.array(xs)), mq)[0,1]:.3f}  min bound/Q {min(bq):.2f}")
        else:
            extra = f"  (on 0.1-0.2: {slope(xs[-2:], mq[-2:]):+.2f})" if p == "gap_grid" else ""
            print(f"{p:9} wrong {wr}  slope Q {slope(xs, mq):+.2f}{extra}  slope LLM calls {slope(xs, mc):+.2f}  min bound/Q {min(bq):.2f}\n          mean Q {line}")
keys = ["param", "P", "grid", "n", "k", "gap", "s", "eps", "delta", "d", "seed", "correct", "Q", "llm_calls", "full", "short", "Dk",
        "Q_stable", "Q_swing", "max_x", "p_change_min", "p_change_med", "nM", "sec"]
with open("results_P.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(keys); [w.writerow([r[k] for k in keys]) for r in res]
