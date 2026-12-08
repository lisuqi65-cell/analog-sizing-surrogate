"""Train and compare surrogate models on the ngspice-generated dataset."""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from models import DESIGN_VARS, TARGETS, LOG_TARGETS, build, physics_features, MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.ensemble import HistGradientBoostingRegressor

def load(path="data/dataset_raw.csv"):
    df = pd.read_csv(path)
    return df[df.ok == 1].reset_index(drop=True)

def metrics(y, p):
    r2 = 1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
    mape = np.mean(np.abs((y - p) / y), 0) * 100
    rmse = np.sqrt(((y - p) ** 2).mean(0))
    return r2, mape, rmse

def fit_predict(name, A, T, B, logy, seed=0):
    if name == "GBDT":
        m = MultiOutputRegressor(HistGradientBoostingRegressor(
            max_iter=500, learning_rate=0.06, max_leaf_nodes=31, random_state=seed), n_jobs=2)
    else:
        m = build(name, seed)
    m.fit(A, T)
    P = m.predict(B)
    if logy:
        for j, t in enumerate(TARGETS):
            if t in LOG_TARGETS:
                P[:, j] = np.exp(P[:, j])
    return P

def main():
    df = load(); tr, te = train_test_split(df, test_size=0.2, random_state=42)
    tr, te = tr.reset_index(drop=True), te.reset_index(drop=True)
    Xtr, Xte = tr[DESIGN_VARS].values, te[DESIGN_VARS].values
    Ytr, Yte = tr[TARGETS].values, te[TARGETS].values
    rows, preds = [], {}
    for name in ["Ridge", "RF", "GBDT", "MLP"]:
        for feats in ["raw", "phys"]:
            A = Xtr if feats == "raw" else physics_features(Xtr)
            B = Xte if feats == "raw" else physics_features(Xte)
            for logy in [False, True]:
                T = Ytr.copy()
                if logy:
                    for j, t in enumerate(TARGETS):
                        if t in LOG_TARGETS:
                            T[:, j] = np.log(T[:, j])
                seeds = [0, 1, 2] if name == "MLP" else [0]
                P = np.mean([fit_predict(name, A, T, B, logy, s) for s in seeds], axis=0)
                r2, mape, rmse = metrics(Yte, P)
                key = f"{name}_{feats}_{'log' if logy else 'lin'}"
                rows.append(dict(model=name, feats=feats, logy=logy, key=key,
                                 mean_r2=float(r2.mean()),
                                 **{f"r2_{t}": float(v) for t, v in zip(TARGETS, r2)},
                                 **{f"mape_{t}": float(v) for t, v in zip(TARGETS, mape)}))
                preds[key] = P
                print(f"{key:20s} meanR2={r2.mean():.4f} " +
                      " ".join(f"{t}:{v:.3f}" for t, v in zip(TARGETS, r2)), flush=True)
    os.makedirs("results", exist_ok=True)
    json.dump(rows, open("results/model_comparison.json", "w"), indent=1)
    np.savez("results/test_preds.npz", Y=Yte, **preds)
    te[["sample_id"] + TARGETS].to_csv("results/test_split.csv", index=False)
    print("saved")

if __name__ == "__main__":
    main()
