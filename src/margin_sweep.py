"""How much safety margin the surrogate screen needs before spending a SPICE run."""
import json, sys, numpy as np
sys.path.insert(0, "src")
from optimize import SPECS, surrogate_search, train_surrogate

def main():
    predict = train_surrogate()
    out = {}
    for name in ["A_relaxed", "C_tight"]:
        spec = SPECS[name]
        for margin in [0.0, 0.02, 0.05, 0.10, 0.15]:
            calls = [surrogate_search(predict, spec, 20, s, margin=margin)[0] for s in range(10)]
            ok = np.array([c if np.isfinite(c) else 999 for c in calls])
            out[f"{name}|{margin}"] = dict(calls=ok.tolist(),
                                           success=float(np.mean(ok <= 20)),
                                           mean=float(ok[ok <= 20].mean()) if (ok <= 20).any() else None)
            print(name, margin, out[f"{name}|{margin}"], flush=True)
    json.dump(out, open("results/margin_sweep.json", "w"), indent=1)

if __name__ == "__main__":
    main()
