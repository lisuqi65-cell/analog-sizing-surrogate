"""Surrogate models: linear baseline, random forest, gradient boosting and a PyTorch MLP."""
import numpy as np, torch, torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

DESIGN_VARS = ["W1", "W3", "W5", "W6", "W7", "CC", "RREF"]
TARGETS = ["gain_db", "gbw_mhz", "pm_deg", "power_mw", "sr_vus"]
LOG_TARGETS = {"gbw_mhz", "power_mw", "sr_vus"}      # strictly positive quantities


def physics_features(X):
    """Hand-crafted features that mirror the first-order design equations."""
    W1, W3, W5, W6, W7, CC, RREF = X[:, 0], X[:, 1], X[:, 2], X[:, 3], X[:, 4], X[:, 5], X[:, 6]
    return np.column_stack([
        np.log(X).astype(float),
        W5 / CC,                       # ~ slew rate  (Itail / Cc)
        np.sqrt(W1 * W5) / CC,         # ~ gm1 / Cc   (unity-gain bandwidth)
        W3 / W5, W6 / W7,              # mirror ratios that set the operating points
        W1 * W5, 1.0 / RREF,
    ])


class MLP(nn.Module):
    def __init__(self, d_in, d_out, hidden=128, depth=3):
        super().__init__()
        layers, d = [], d_in
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.GELU()]
            d = hidden
        layers += [nn.Linear(d, d_out)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class MLPRegressor:
    """Multi-output MLP trained on standardised inputs / targets with early stopping."""
    def __init__(self, hidden=128, depth=3, epochs=600, lr=2e-3, seed=0, batch=256):
        self.kw = dict(hidden=hidden, depth=depth, epochs=epochs, lr=lr,
                       seed=seed, batch=batch)

    def fit(self, X, y):
        torch.manual_seed(self.kw["seed"]); np.random.seed(self.kw["seed"])
        self.xs, self.ys = StandardScaler().fit(X), StandardScaler().fit(y)
        Xt = torch.tensor(self.xs.transform(X), dtype=torch.float32)
        yt = torch.tensor(self.ys.transform(y), dtype=torch.float32)
        n_val = max(64, int(0.1 * len(Xt)))
        perm = torch.randperm(len(Xt), generator=torch.Generator().manual_seed(self.kw["seed"]))
        Xt, yt = Xt[perm], yt[perm]
        Xv, yv = Xt[:n_val], yt[:n_val]
        Xt, yt = Xt[n_val:], yt[n_val:]
        self.model = MLP(Xt.shape[1], yt.shape[1], self.kw["hidden"], self.kw["depth"])
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.kw["lr"], weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.kw["epochs"])
        lossf = nn.MSELoss()
        best, best_state, patience = 1e9, None, 0
        for ep in range(self.kw["epochs"]):
            self.model.train()
            idx = torch.randperm(len(Xt))
            for i in range(0, len(Xt), self.kw["batch"]):
                b = idx[i:i + self.kw["batch"]]
                opt.zero_grad(); loss = lossf(self.model(Xt[b]), yt[b]); loss.backward(); opt.step()
            sched.step()
            self.model.eval()
            with torch.no_grad():
                vl = lossf(self.model(Xv), yv).item()
            if vl < best - 1e-5:
                best, best_state, patience = vl, {k: v.clone() for k, v in self.model.state_dict().items()}, 0
            else:
                patience += 1
                if patience > 80:
                    break
        self.model.load_state_dict(best_state)
        return self

    def predict(self, X):
        self.model.eval()
        with torch.no_grad():
            p = self.model(torch.tensor(self.xs.transform(X), dtype=torch.float32)).numpy()
        return self.ys.inverse_transform(p)


class Ensemble:
    """Average of several MLP seeds (reduces variance of the surrogate)."""
    def __init__(self, n=3, **kw):
        self.members = [MLPRegressor(seed=s, **kw) for s in range(n)]

    def fit(self, X, y):
        for m in self.members:
            m.fit(X, y)
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.members], axis=0)


def build(name, seed=0):
    if name == "Ridge":
        return Ridge(alpha=1.0)
    if name == "RF":
        return RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=2, random_state=seed)
    if name == "GBDT":
        return HistGradientBoostingRegressor(max_iter=600, learning_rate=0.06,
                                             max_leaf_nodes=31, random_state=seed)
    if name == "MLP":
        return MLPRegressor(seed=seed)
    raise ValueError(name)
