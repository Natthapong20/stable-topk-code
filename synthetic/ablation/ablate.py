import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "iid"))
import synth_iid
def run(variant, **kw):
    synth_iid.EXE = os.path.join(HERE, "unitopk_full" if variant == "full" else "unitopk_noC")
    r = synth_iid.run(**kw); r["variant"] = variant; return r
if __name__ == "__main__":
    import time
    for v in ["full", "noC"]:
        t = time.time(); r = run(v, seed=0); print(v, r["Q"], r["correct"], r["Q_stable"], r["Q_swing"], round(time.time()-t, 2))
