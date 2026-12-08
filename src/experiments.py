"""Auxiliary experiments: learning curve vs dataset size, and surrogate feasibility precision."""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from models import DESIGN_VARS, TARGETS, build, MLPRegressor
from train import load, metrics, fit_predict
from optimize import SPECS, feasible, slack
from sklearn.model_selection import train_test_split

def learning_curve():
    df = load()
    tr, te = train_test_split(df, test_size=0.2, random_state=42)
    te = te.reset_index(drop=True)
    Xte, Yte = te[DESIGN_VARS].values, te[TARGETS].values
    out = {"n": [], "MLP": [], "MLP_std": [], "GBDT": []}
    for n in [100, 200, 400, 800, 1200, len(tr)]:
        r_mlp = []
        for seed in range(3):
            sub = tr.sample(n=min(n, len(tr)), random_state=seed)
            T = sub[TARGETS].values.copy()
            for j, t in enumerate(TARGETS):
                if t in ("gbw_mhz", "power_mw", "sr_vus"):
                    T[:, j] = np.log(T[:, j])
            m = MLPRegressor(seed=seed).fit(sub[DESIGN_VARS].values, T)
            P = m.predict(Xte)
            for j, t in enumerate(TARGETS):
                if t in ("gbw_mhz", "power_mw", "sr_vus"):
                    P[:, j] = np.exp(P[:, j])
            r_mlp.append(metrics(Yte, P)[0].mean())
        T = tr.sample(n=min(n, len(tr)), random_state=0)
        Tg = T[TARGETS].values.copy()
        for j, t in enumerate(TARGETS):
            if t in ("gbw_mhz", "power_mw", "sr_vus"):
                Tg[:, j] = np.log(Tg[:, j])
        P = fit_predict("GBDT", T[DESIGN_VARS].values, Tg, Xte, True)
        out["n"].append(n); out["MLP"].append(float(np.mean(r_mlp)))
        out["MLP_std"].append(float(np.std(r_mlp))); out["GBDT"].append(float(metrics(Yte, P)[0].mean()))
        print(n, out["MLP"][-1], out["GBDT"][-1], flush=True)
    return out

def feasibility_precision():
    """On the held-out split: does the surrogate correctly flag feasible designs?"""
    z = np.load("results/test_preds.npz"); Y = z["Y"]; P = z["MLP_raw_log"]
    te = pd.read_csv("results/test_split.csv")
    out = {}
    for name, spec in SPECS.items():
        true = feasible(Y, spec); pred = feasible(P, spec)
        tp = int((true & pred).sum()); fp = int((~true & pred).sum())
        fn = int((true & ~pred).sum())
        out[name] = dict(spec=spec, n_true=int(true.sum()), n_pred=int(pred.sum()),
                         tp=tp, fp=fp, fn=fn,
                         precision=float(tp / max(1, tp + fp)), recall=float(tp / max(1, tp + fn)))
        print(name, out[name], flush=True)
    return out

def main():
    res = {"scaling": learning_curve(), "feasibility": feasibility_precision()}
    json.dump(res, open("results/experiments.json", "w"), indent=1)

if __name__ == "__main__":
    main()
