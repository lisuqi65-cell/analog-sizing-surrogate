"""Sample the 7-D design space with Latin hypercube sampling and simulate each point."""
import sys, os, json, time
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import circuit

# design variable ranges: W in um, Cc in pF, Rref in kOhm
BOUNDS = dict(W1=(4, 40), W3=(3, 25), W5=(6, 50), W6=(20, 140), W7=(10, 120),
              CC=(0.5, 3.0), RREF=(70, 180))
NAMES = list(BOUNDS)
OUTS = ["gain_db", "gbw_mhz", "pm_deg", "power_mw", "sr_vus", "overshoot"]

def lhs(n, seed):
    from scipy.stats import qmc
    s = qmc.LatinHypercube(d=len(NAMES), seed=seed).random(n)
    lo = np.array([BOUNDS[k][0] for k in NAMES])
    hi = np.array([BOUNDS[k][1] for k in NAMES])
    return lo + s * (hi - lo)

def work(p):
    return circuit.measure(list(p))

def main(n=2400, seed=2026, out="data/dataset_raw.csv"):
    X = lhs(n, seed)
    t0 = time.time()
    with Pool(2) as pool:
        rows = pool.map(work, list(X), chunksize=8)
    import pandas as pd
    df = pd.DataFrame(np.asarray(X), columns=NAMES)
    for k in OUTS:
        df[k] = [r[k] for r in rows]
    df["ok"] = [r["ok"] for r in rows]
    df["sample_id"] = np.arange(n)
    df.to_csv(out, index=False)
    print(f"{n} points in {time.time()-t0:.0f}s, converged {df.ok.sum()}")

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2400)
