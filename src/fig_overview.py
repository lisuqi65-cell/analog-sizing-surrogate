"""Figure 1: (a) op-amp block diagram with design variables, (b) overall pipeline."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Circle
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC"]
plt.rcParams["axes.unicode_minus"] = False
C1, C2, C3 = "#2f5d8a", "#c0504d", "#4f8a5b"

def box(ax, x, y, w, h, txt, fs=8.5, fc="#eef3f8", ec=C1, lw=1.2, r=0.06):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0.02,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x, y, txt, ha="center", va="center", fontsize=fs, linespacing=1.4)

def arrow(ax, p1, p2, color="k", lw=1.2, style="-|>", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=11,
                                 color=color, lw=lw, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}"))

def amp(ax, x, y, w, h, label, sub):
    ax.add_patch(Polygon([[x - w / 2, y - h / 2], [x + w / 2, y], [x - w / 2, y + h / 2]],
                         closed=True, fc="#f7f9fc", ec=C1, lw=1.3))
    ax.text(x - w / 2 + 0.16, y + 0.13, label, fontsize=9.5, ha="left", va="center")
    ax.text(x - w / 2 + 0.12, y - 0.22, sub, fontsize=7.4, ha="left", va="center", color="0.25")

def panel_a(ax):
    ax.set_xlim(0, 10.4); ax.set_ylim(0, 4.6); ax.axis("off")
    ax.text(0.05, 4.45, "(a) 两级 Miller 运放结构与设计变量", fontsize=9.5, fontweight="bold")
    y = 2.5
    amp(ax, 3.1, y, 1.5, 1.2, "$A_1$", "$g_{m1}R_{o1}$")
    amp(ax, 6.7, y, 1.5, 1.2, "$A_2$", "$g_{m6}R_{o2}$")
    ax.text(2.55, y - 0.95, "M1–M5", fontsize=8, ha="center")
    ax.text(6.35, y - 0.95, "M6, M7", fontsize=8, ha="center")
    # input
    ax.plot([0.45, 2.35], [y, y], color="k", lw=1.1)
    ax.plot([0.45], [y], "k.", ms=4)
    ax.text(0.72, y + 0.24, "$v_{in}$", fontsize=8.5, ha="center")
    ax.text(2.28, y + 0.20, "$-$", fontsize=9, ha="center")
    ax.text(0.12, y - 0.55, "差分输入", fontsize=7.6, color="0.3")
    # stage 1 -> stage 2
    ax.plot([3.85, 4.55], [y, y], color="k", lw=1.1)
    ax.plot([4.55, 4.55], [y, y + 0.35], color="k", lw=1.1)
    ax.plot([4.55, 5.95], [y + 0.35, y + 0.35], color="k", lw=1.1)
    ax.plot([5.95, 5.95], [y + 0.35, y], color="k", lw=1.1)
    ax.text(4.9, y + 0.52, "$o_1$", fontsize=8.5)
    ax.plot([4.55, 4.55], [y, y - 0.55], color="k", lw=1.1)
    # output
    ax.plot([7.45, 8.6], [y, y], color="k", lw=1.1)
    ax.text(8.65, y, "$v_{out}$", fontsize=8.5, va="center")
    ax.plot([8.6, 8.6], [y, y - 0.7], color="k", lw=1.1)
    ax.plot([8.25, 8.95], [y - 0.7, y - 0.7], color="k", lw=1.8)
    ax.plot([8.25, 8.95], [y - 0.85, y - 0.85], color="k", lw=1.8)
    ax.plot([8.6, 8.6], [y - 0.85, y - 1.15], color="k", lw=1.1)
    ax.text(9.1, y - 0.78, "$C_L$", fontsize=8, va="center")
    # Miller cap feedback
    ax.plot([4.55, 4.55], [y - 0.55, y - 1.45], color=C2, lw=1.2)
    ax.plot([4.55, 7.9, 7.9], [y - 1.45, y - 1.45, y - 1.45], color=C2, lw=1.2)
    ax.plot([7.9, 7.9], [y - 1.45, y], color=C2, lw=1.2)
    ax.plot([6.05, 6.05], [y - 1.45, y - 1.45], color=C2, lw=1.2)
    ax.plot([6.05, 6.05], [y - 1.45, y - 1.45], color=C2, lw=1.2)
    ax.plot([5.93, 5.93], [y - 1.62, y - 1.28], color=C2, lw=2.0)
    ax.plot([6.17, 6.17], [y - 1.62, y - 1.28], color=C2, lw=2.0)
    ax.text(6.05, 0.66, "$C_c$（Miller 补偿电容）", fontsize=8.2, color=C2, ha="center", va="center")
    ax.plot([8.6, 8.6], [y, y], color="k")
    # bias note
    ax.text(0.35, 0.18, "7 个设计变量：$W_1,W_3,W_5,W_6,W_7$（µm），$C_c$（pF），$R_{ref}$（kΩ）；"
                        "其余尺寸固定，$V_{DD}=3.3$ V", fontsize=7.4, color="0.15")

def panel_b(ax):
    ax.set_xlim(0, 10.4); ax.set_ylim(0, 4.6); ax.axis("off")
    ax.text(0.05, 4.45, "(b) 数据生成与代理模型驱动的尺寸优化流程", fontsize=9.5, fontweight="bold")
    y1, y2 = 3.35, 1.85
    box(ax, 1.05, y1, 1.85, 0.62, "LHS 采样\n7 维设计空间", fs=7.8)
    box(ax, 3.25, y1, 1.85, 0.62, "ngspice 网表\n自动生成", fs=7.8)
    box(ax, 5.45, y1, 1.85, 0.62, "OP / AC / TRAN\n批量仿真", fs=7.8)
    box(ax, 7.75, y1, 2.20, 0.62, "5 项性能指标\n2305 组数据", fs=7.8, fc="#fdf2e9", ec=C2)
    arrow(ax, (1.98, y1), (2.32, y1)); arrow(ax, (4.18, y1), (4.52, y1)); arrow(ax, (6.38, y1), (6.65, y1))
    box(ax, 1.05, y2, 1.85, 0.62, "训练 / 测试\n8:2 划分", fs=7.8)
    box(ax, 3.25, y2, 1.85, 0.62, "代理模型\nRidge/RF/GBDT/MLP", fs=7.6)
    box(ax, 5.45, y2, 1.85, 0.62, "200k 候选解\n代理筛选", fs=7.8, fc="#eef7ee", ec=C3)
    box(ax, 7.75, y2, 2.20, 0.62, "SPICE 验证\n→ 满足规格的设计", fs=7.8, fc="#eef7ee", ec=C3)
    ax.plot([7.75, 7.75], [y1 - 0.31, 2.62], color="0.35", ls="--", lw=1.0)
    ax.plot([7.75, 1.05], [2.62, 2.62], color="0.35", ls="--", lw=1.0)
    ax.plot([1.05, 1.05], [2.62, y2 + 0.31], color="0.35", ls="--", lw=1.0)
    arrow(ax, (1.05, 2.70), (1.05, y2 + 0.31), color="0.35")
    ax.text(4.35, 2.42, "离线数据集（一次性）", fontsize=7.2, color="0.3", ha="center")
    arrow(ax, (1.98, y2), (2.32, y2)); arrow(ax, (4.18, y2), (4.52, y2)); arrow(ax, (6.38, y2), (6.65, y2))
    ax.text(9.05, 0.92, "在线寻优只需个位数次 SPICE 调用", fontsize=7.4, color=C3, ha="right")

def main(path="figs/fig1_overview.png"):
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 4.9), dpi=230)
    panel_a(axes[0]); panel_b(axes[1])
    fig.tight_layout(pad=0.25, h_pad=0.4)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    print("saved", path)

if __name__ == "__main__":
    main()
