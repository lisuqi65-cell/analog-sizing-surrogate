"""Spec-driven sizing: surrogate-assisted search vs direct SPICE search.

Three strategies, all judged by the number of *SPICE* simulations needed to find a
design that satisfies every specification:
  RS   : uniform random search with the SPICE simulator in the loop
  BO   : Gaussian-process Bayesian optimisation with the SPICE simulator in the loop
  SA   : screen a large candidate pool with the trained surrogate, then verify
"""
import os, sys, json, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from models import DESIGN_VARS, TARGETS, physics_features, MLPRegressor
import circuit
from multiprocessing import Pool

BOUNDS = dict(W1=(4, 40), W3=(3, 25), W5=(6, 50), W6=(20, 140), W7=(10, 120),
              CC=(0.5, 3.0), RREF=(70, 180))
LO = np.array([BOUNDS[k][0] for k in DESIGN_VARS]); HI = np.array([BOUNDS[k][1] for k in DESIGN_VARS])
SPECS = {
    # name: (gain_db >=, gbw_mhz >=, pm_deg >=, power_mw <=, sr_vus >=)
    # feasibility over the 2305 simulated designs: 3.2 % / 0.8 % / 0.2 %
    "A_relaxed": (70.0, 45.0, 55.0, 2.0, 70.0),
    "B_strict":  (72.0, 65.0, 60.0, 2.0, 50.0),
    "C_tight":   (74.0, 55.0, 65.0, 1.5, 50.0),
}
SIGN = np.array([1, 1, 1, -1, 1], float)        # +1: larger is better, -1: smaller is better

def to_perf(arr):                                # arr -> (..., 5) metric matrix
    return np.asarray(arr, float)

def slack(perf, spec):
    spec = np.asarray(spec, float)
    return (perf - spec) * SIGN                 # >0 means the spec is met

def feasible(perf, spec):
    return np.all(slack(perf, spec) > 0, axis=-1)

_ORACLE_CACHE = {}
WORST = np.array([0.0, 0.0, -180.0, 99.0, 0.0])   # replacement for non-converged runs
def oracle(p):
    key = tuple(np.round(p, 6))
    if key not in _ORACLE_CACHE:
        r = circuit.measure(list(p))
        v = np.array([r["gain_db"], r["gbw_mhz"], r["pm_deg"], r["power_mw"], r["sr_vus"]], float)
        v = np.where(np.isnan(v), WORST, v)      # a failed simulation is a useless design
        _ORACLE_CACHE[key] = v.tolist()
    return np.array(_ORACLE_CACHE[key])

def oracle_batch(pool, Ps):
    return np.array(pool.map(oracle, list(Ps), chunksize=2))

def random_search(spec, budget, seeds, n_proc=2):
    out = {}
    with Pool(n_proc) as pool:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            first, cur = np.nan, None
            done = 0
            while done < budget:
                b = min(8, budget - done)
                P = LO + rng.random((b, 7)) * (HI - LO)
                F = oracle_batch(pool, P)
                for i in range(b):
                    done += 1
                    if feasible(F[i], spec):
                        first = done; break
                if not np.isnan(first):
                    break
            out[seed] = first if not np.isnan(first) else np.inf
    return out

def bayes_opt(spec, budget, seed, n_init=12):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C
    from scipy.stats import norm
    rng = np.random.default_rng(seed)
    Xs = LO + rng.random((n_init, 7)) * (HI - LO)
    F = np.array([oracle(x) for x in Xs])
    y = slack(F, spec).min(axis=1)
    first = np.nan
    for i in range(n_init):
        if feasible(F[i], spec):
            first = i + 1; break
    calls = n_init
    if np.isnan(first):
        while calls < budget:
            gp = GaussianProcessRegressor(C(1.0) * Matern(length_scale=np.ones(7), nu=2.5),
                                          normalize_y=True, alpha=1e-4, random_state=seed)
            gp.fit(Xs, y)
            cand = LO + rng.random((4000, 7)) * (HI - LO)
            mu, sd = gp.predict(cand, return_std=True)
            sd = np.maximum(sd, 1e-6)
            z = (mu - y.max()) / sd
            ei = sd * (z * norm.cdf(z) + norm.pdf(z))
            x = cand[int(np.argmax(ei))]
            f = oracle(x); calls += 1
            Xs = np.vstack([Xs, x]); y = np.append(y, slack(f, spec).min())
            if feasible(f, spec):
                first = calls; break
    return first if not np.isnan(first) else np.inf, calls, np.column_stack([Xs, y])

def train_surrogate():
    df = pd.read_csv("data/dataset_raw.csv"); df = df[df.ok == 1]
    X, Y = df[DESIGN_VARS].values, df[TARGETS].values
    T = Y.copy()
    for j, t in enumerate(TARGETS):
        if t in ("gbw_mhz", "power_mw", "sr_vus"):
            T[:, j] = np.log(T[:, j])
    ens = [MLPRegressor(seed=s, epochs=500).fit(X, T) for s in range(3)]
    def predict(P):
        pr = np.mean([m.predict(P) for m in ens], axis=0)
        for j, t in enumerate(TARGETS):
            if t in ("gbw_mhz", "power_mw", "sr_vus"):
                pr[:, j] = np.exp(pr[:, j])
        return pr
    return predict

def surrogate_search(predict, spec, budget, seed, pool_size=200000, margin=0.05):
    rng = np.random.default_rng(seed)
    P = LO + rng.random((pool_size, 7)) * (HI - LO)
    pr = predict(P)
    s = slack(pr, spec)
    # require a safety margin on every spec before spending a SPICE run
    s = s - np.abs(margin * np.asarray(spec, float))
    order = np.argsort(-s.min(axis=1))
    calls = 0
    for idx in order:
        if calls >= budget:
            return np.inf, calls, None
        calls += 1
        f = oracle(P[idx])
        if feasible(f, spec):
            return calls, calls, (P[idx], pr[idx], f)
    return np.inf, calls, None

def main():
    t0 = time.time()
    seeds = list(range(10))
    predict = train_surrogate()
    print("surrogate trained", flush=True)
    res = {}
    for name, spec in SPECS.items():
        rs = random_search(spec, 150, seeds)
        sa_calls, gaps = [], []
        for s in seeds:
            c, _, info = surrogate_search(predict, spec, 40, s)
            sa_calls.append(c)
            if info is not None:
                gaps.append(dict(pred=info[1].tolist(), sim=info[2].tolist()))
        bo_first, bo_hist = {}, []
        for s in seeds:
            first, calls, hist = bayes_opt(spec, 150, s)
            bo_first[s] = first; bo_hist.append(hist)
        res[name] = dict(spec=spec, rs=rs, bo=bo_first, sa=sa_calls, gaps=gaps)
        def stats(d):
            v = np.array([x if np.isfinite(x) else 1e9 for x in d.values()]) if isinstance(d, dict) else np.array([x if np.isfinite(x) else 1e9 for x in d])
            return dict(success=float(np.mean(v <= 150)), median=float(np.median(v[v < 1e9])) if (v < 1e9).any() else None)
        print(name, "RS", stats(rs), "BO", stats(bo_first), "SA", stats(sa_calls), flush=True)
        np.save(f"results/bo_hist_{name}.npy", np.array(bo_hist, dtype=object), allow_pickle=True)
    json.dump(res, open("results/optimize.json", "w"), indent=1)
    print("done %.0fs" % (time.time() - t0))

if __name__ == "__main__":
    main()
