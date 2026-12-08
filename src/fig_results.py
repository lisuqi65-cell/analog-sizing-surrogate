"""Figures 2-5: design space, surrogate parity, model comparison, sizing optimisation."""
import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["font.size"] = 8
plt.rcParams["axes.titlesize"] = 8.5
plt.rcParams["legend.fontsize"] = 7
plt.rcParams["xtick.labelsize"] = 7
plt.rcParams["ytick.labelsize"] = 7
C1, C2, C3, C4 = "#2f5d8a", "#c0504d", "#4f8a5b", "#8064a2"
NAMES = ["gain_db", "gbw_mhz", "pm_deg", "power_mw", "sr_vus"]
CN = ["增益 (dB)", "带宽 GBW (MHz)", "相位裕度 (°)", "功耗 (mW)", "压摆率 (V/µs)"]

def fig_space(df, path="figs/fig2_design_space.png"):
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.65), dpi=230,
                           gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.32))
    vars_ = ["W1", "W3", "W5", "W6", "W7", "CC", "RREF"]
    lab = ["$W_1$", "$W_3$", "$W_5$", "$W_6$", "$W_7$", "$C_c$", "$R_{ref}$"]
    M = np.array([[abs(pd.Series(df[v]).corr(pd.Series(df[t]), method="spearman")) for t in NAMES] for v in vars_])
    im = ax[0].imshow(M, cmap="Blues", vmin=0, vmax=0.9, aspect="auto")
    ax[0].set_xticks(range(5), ["增益", "GBW", "PM", "功耗", "SR"], rotation=35, ha="right")
    ax[0].set_yticks(range(7), lab)
    for i in range(7):
        for j in range(5):
            ax[0].text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=6.6,
                       color="white" if M[i, j] > 0.5 else "0.2")
    ax[0].set_title("(a) 设计变量与性能的 Spearman 相关性绝对值", fontsize=8)
    ax[0].tick_params(length=0)
    for s in ax[0].spines.values(): s.set_visible(False)
    fig.colorbar(im, ax=ax[0], fraction=0.045, pad=0.02).ax.tick_params(labelsize=6)

    sc = ax[1].scatter(df.power_mw, df.gbw_mhz, c=df.pm_deg, s=3.2, cmap="viridis", vmin=0, vmax=90, lw=0)
    ax[1].set_xlabel("功耗 (mW)"); ax[1].set_ylabel("GBW (MHz)")
    ax[1].axvline(2.0, color=C2, ls="--", lw=0.9); ax[1].axhline(65, color=C2, ls="--", lw=0.9)
    ax[1].set_title("(b) 2305 个设计点的功耗–带宽分布（颜色为相位裕度）", fontsize=8)
    fig.colorbar(sc, ax=ax[1], fraction=0.045, pad=0.02, label="PM (°)").ax.tick_params(labelsize=6)
    ax[1].text(2.08, 5, "规格 B 边界", fontsize=6.5, color=C2, rotation=90, va="bottom")
    fig.tight_layout(pad=0.25)
    fig.savefig(path, bbox_inches="tight", facecolor="white"); print("saved", path)

def fig_parity(path="figs/fig3_parity.png"):
    z = np.load("results/test_preds.npz"); Y = z["Y"]; P = z["MLP_raw_log"]
    fig, axs = plt.subplots(1, 5, figsize=(7.1, 1.75), dpi=230)
    for j, ax in enumerate(axs):
        y, p = Y[:, j], P[:, j]
        r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        ax.scatter(y, p, s=2.2, alpha=0.5, color=C1, lw=0)
        lo, hi = min(y.min(), p.min()), max(y.max(), p.max())
        ax.plot([lo, hi], [lo, hi], color=C2, lw=0.8, ls="--")
        ax.set_title(CN[j], fontsize=7.2)
        ax.text(0.05, 0.93, f"$R^2$={r2:.3f}", transform=ax.transAxes, fontsize=6.8, va="top")
        ax.tick_params(labelsize=6, length=2)
        if j == 0: ax.set_ylabel("代理模型预测", fontsize=7)
        ax.set_xlabel("SPICE 仿真值", fontsize=7, labelpad=1)
    fig.tight_layout(pad=0.3, w_pad=0.5)
    fig.savefig(path, bbox_inches="tight", facecolor="white"); print("saved", path)

def fig_models(path="figs/fig4_models.png"):
    rows = json.load(open("results/model_comparison.json"))
    best = {}
    for r in rows:
        if r["model"] not in best or r["mean_r2"] > best[r["model"]]["mean_r2"]:
            best[r["model"]] = r
    scal = json.load(open("results/experiments.json"))["scaling"]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5), dpi=230, gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.3))
    models = ["Ridge", "RF", "GBDT", "MLP"]
    cols = [C4, "#7f7f7f", C3, C1]
    w = 0.2; xs = np.arange(5)
    for k, (m, c) in enumerate(zip(models, cols)):
        v = [best[m][f"r2_{t}"] for t in NAMES]
        ax[0].bar(xs + (k - 1.5) * w, v, w, label=m, color=c, edgecolor="none")
    ax[0].set_xticks(xs, ["增益", "GBW", "PM", "功耗", "SR"])
    ax[0].set_ylim(0.6, 1.02); ax[0].set_ylabel("测试集 $R^2$")
    ax[0].legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16),
                 columnspacing=1.2, handlelength=0.9)
    ax[0].set_title("", fontsize=8)
    ax[0].text(-0.13, 1.03, "(a) 四种代理模型的逐指标精度", transform=ax[0].transAxes, fontsize=8)
    ax[0].tick_params(length=2)

    ax[1].errorbar(scal["n"], scal["MLP"], yerr=scal["MLP_std"], marker="o", ms=3, color=C1,
                   lw=1.1, capsize=2, label="MLP")
    ax[1].plot(scal["n"], scal["GBDT"], marker="s", ms=3, color=C3, lw=1.1, label="GBDT")
    ax[1].set_xscale("log"); ax[1].set_xlabel("训练样本数"); ax[1].set_ylabel("平均 $R^2$（5 项指标）")
    ax[1].legend(frameon=False, loc="lower right")
    ax[1].text(-0.18, 1.03, "(b) 精度随数据量的变化", transform=ax[1].transAxes, fontsize=8)
    ax[1].grid(alpha=0.25, lw=0.5)
    ax[1].tick_params(length=2)
    fig.tight_layout(pad=0.25)
    fig.savefig(path, bbox_inches="tight", facecolor="white"); print("saved", path)

def _first_from_sa(v):
    return np.array([x if np.isfinite(x) else 1e9 for x in v])

def fig_opt(path="figs/fig5_optimize.png"):
    r = json.load(open("results/optimize.json"))
    budgets = np.array([1, 2, 3, 5, 8, 12, 20, 30, 45, 60, 90, 120, 150])
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6), dpi=230, gridspec_kw=dict(width_ratios=[1.2, 1], wspace=0.3))
    styles = {"rs": ("#7f7f7f", "s", ":"), "bo": (C1, "^", "--"), "sa": (C3, "o", "-")}
    names = {"rs": "随机搜索 + SPICE", "bo": "GP 贝叶斯优化 + SPICE", "sa": "代理筛选 + 验证"}
    for key, (c, mk, ls) in styles.items():
        for spec, alpha, lw in (("B_strict", 0.35, 0.8), ("C_tight", 1.0, 1.2)):
            d = r[spec][key]
            arr = np.array([x if np.isfinite(x) else 1e9 for x in (d.values() if isinstance(d, dict) else d)])
            ax[0].plot(budgets, [np.mean(arr <= b) for b in budgets], color=c, ls=ls, marker=mk,
                       ms=2.4, lw=lw, alpha=alpha, label=names[key] if spec == "C_tight" else None)
    ax[0].set_xscale("log"); ax[0].set_xlabel("允许的 SPICE 仿真次数")
    ax[0].set_ylabel("找到可行设计的成功率")
    ax[0].set_ylim(-0.03, 1.03); ax[0].grid(alpha=0.25, lw=0.5)
    ax[0].legend(frameon=False, loc="lower right", fontsize=6.4, handlelength=1.6, bbox_to_anchor=(1.0, 0.02))
    ax[0].text(-0.16, 1.04, "(a) 成功率–仿真预算（粗线：规格 C，细线：规格 B）",
               transform=ax[0].transAxes, fontsize=7.6)
    ax[0].tick_params(length=2)

    specs = ["A_relaxed", "B_strict", "C_tight"]
    B = 150.0
    avg = []
    for s_ in specs:
        d = r[s_]
        row = []
        for key in ("rs", "bo", "sa"):
            arr = np.array([x if np.isfinite(x) else 1e9 for x in (d[key].values() if isinstance(d[key], dict) else d[key])])
            row.append(float(np.minimum(arr, B).mean()))
        avg.append(row)
    avg = np.array(avg)
    x = np.arange(3); w = 0.26
    for i, (key, (c, _, _)) in enumerate(styles.items()):
        ax[1].bar(x + (i - 1) * w, avg[:, i], w, color=c, label=names[key].split(" +")[0], edgecolor="none")
        for xi, v in zip(x + (i - 1) * w, avg[:, i]):
            ax[1].text(xi, v + 3, f"{v:.1f}", ha="center", fontsize=6.2)
    ax[1].set_xticks(x, ["规格 A\n(3.2%)", "规格 B\n(0.8%)", "规格 C\n(0.2%)"])
    ax[1].set_ylabel("平均 SPICE 次数"); ax[1].set_ylim(0, 175)
    ax[1].legend(frameon=False, fontsize=6.4, loc="upper left")
    ax[1].text(-0.18, 1.04, "(b) 平均仿真开销（失败按 150 次计）", transform=ax[1].transAxes, fontsize=7.6)
    ax[1].tick_params(length=2); ax[1].grid(axis="y", alpha=0.25, lw=0.5)
    fig.tight_layout(pad=0.25)
    fig.savefig(path, bbox_inches="tight", facecolor="white"); print("saved", path)

if __name__ == "__main__":
    df = pd.read_csv("data/dataset_raw.csv"); df = df[df.ok == 1]
    fig_space(df); fig_parity(); fig_models(); fig_opt()

def fig_learning(path="figs/fig_learning.png"):
    scal = json.load(open("results/experiments.json"))["scaling"]
    fig, ax = plt.subplots(figsize=(4.6, 2.3), dpi=240)
    ax.errorbar(scal["n"], scal["MLP"], yerr=scal["MLP_std"], marker="o", ms=3, color=C1, lw=1.2,
                capsize=2, label="MLP")
    ax.plot(scal["n"], scal["GBDT"], marker="s", ms=3, color=C3, lw=1.2, label="GBDT")
    ax.set_xscale("log"); ax.set_xlabel("训练样本数"); ax.set_ylabel("平均 $R^2$（5 项指标）")
    ax.legend(frameon=False, loc="lower right"); ax.grid(alpha=0.25, lw=0.5); ax.tick_params(length=2)
    fig.tight_layout(pad=0.2)
    fig.savefig(path, bbox_inches="tight", facecolor="white"); print("saved", path)
