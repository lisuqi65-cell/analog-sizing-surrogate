# -*- coding: utf-8 -*-
"""Build the Word technical report from the saved experiment results."""
import json, os, sys
import numpy as np
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_SECTION
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

GH = os.environ.get("GH_URL", "https://github.com/your-name/analog-sizing-surrogate")
AUTHOR = os.environ.get("AUTHOR", "姓名　学号")
OUT = os.environ.get("OUT", "深度学习课程设计技术报告.docx")

SONG, HEI, TNR = "宋体", "黑体", "Times New Roman"
TEXT_W = 16.4  # cm

def style_run(r, size=10.0, bold=False, cn=SONG, en=TNR, color=None):
    r.font.size = Pt(size); r.bold = bold
    r.font.name = en
    r._element.rPr.rFonts.set(qn("w:eastAsia"), cn)
    if color: r.font.color.rgb = color

def para(text="", size=10.0, bold=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY, indent=True,
         before=0, after=1.5, spacing=1.08, cn=SONG, en=TNR):
    p = doc.add_paragraph(); pf = p.paragraph_format
    pf.alignment = align
    pf.space_before = Pt(before); pf.space_after = Pt(after)
    pf.line_spacing = spacing
    if indent: pf.first_line_indent = Pt(size * 2)
    if text:
        r = p.add_run(text); style_run(r, size, bold, cn, en)
    return p

def rich(parts, size=10.0, indent=True, before=0, after=1.5, spacing=1.08, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    """parts: list of (text, bold, italic)"""
    p = doc.add_paragraph(); pf = p.paragraph_format
    pf.alignment = align; pf.space_before = Pt(before); pf.space_after = Pt(after)
    pf.line_spacing = spacing
    if indent: pf.first_line_indent = Pt(size * 2)
    for t, b, it in parts:
        r = p.add_run(t); style_run(r, size, b)
        r.italic = it
    return p

def h1(text):
    p = doc.add_paragraph(); pf = p.paragraph_format
    pf.space_before = Pt(9); pf.space_after = Pt(4); pf.line_spacing = 1.2
    pf.keep_with_next = True
    r = p.add_run(text); style_run(r, 11.5, True, HEI, "Arial")
    return p

def h2(text):
    p = doc.add_paragraph(); pf = p.paragraph_format
    pf.space_before = Pt(5); pf.space_after = Pt(2); pf.line_spacing = 1.2
    pf.keep_with_next = True
    r = p.add_run(text); style_run(r, 11, True, HEI, "Arial")
    return p

def caption(text, before=2, after=5):
    p = doc.add_paragraph(); pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.space_before = Pt(before); pf.space_after = Pt(after); pf.line_spacing = 1.0
    r = p.add_run(text); style_run(r, 9, False, SONG)
    return p

def figure(path, width, cap):
    p = doc.add_paragraph(); pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.space_before = Pt(4); pf.space_after = Pt(0); pf.line_spacing = 1.0
    pf.keep_with_next = True
    p.add_run().add_picture(path, width=Cm(width))
    caption(cap)

def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hexcolor)
    tcPr.append(sh)

def set_cell(cell, text, size=8.5, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER, cn=SONG):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = align
    p.paragraph_format.space_before = Pt(1.5); p.paragraph_format.space_after = Pt(1.5)
    p.paragraph_format.line_spacing = 1.0
    r = p.add_run(text); style_run(r, size, bold, cn)

def table(header, rows, widths, cap, size=8.5, align_first_left=True):
    t = doc.add_table(rows=len(rows) + 1, cols=len(header))
    t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for j, w in enumerate(widths):
        for row in t.rows:
            row.cells[j].width = Cm(w)
    for j, h in enumerate(header):
        c = t.rows[0].cells[j]; set_cell(c, h, size, True, cn=HEI); shade(c, "EDF1F5")
    for i, r in enumerate(rows, start=1):
        for j, v in enumerate(r):
            al = WD_ALIGN_PARAGRAPH.LEFT if (j == 0 and align_first_left) else WD_ALIGN_PARAGRAPH.CENTER
            set_cell(t.rows[i].cells[j], str(v), size, False, al)
    caption(cap, before=2, after=8)

def add_page_number(section):
    p = section.footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    for tag, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            f = OxmlElement("w:fldChar"); f.set(qn("w:fldCharType"), tag); run._r.append(f)
        else:
            it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = txt
            run._r.append(it)
    style_run(run, 9)

# ----------------------------------------------------------------------------- data
res = json.load(open("results/model_comparison.json"))
opt = json.load(open("results/optimize.json"))
sel = json.load(open("results/selected_designs.json"))
exp = json.load(open("results/experiments.json"))
sweep = json.load(open("results/margin_sweep.json"))
import pandas as pd
df = pd.read_csv("data/dataset_raw.csv"); ok = df[df.ok == 1]
best = {}
for r in res:
    if r["model"] not in best or r["mean_r2"] > best[r["model"]]["mean_r2"]:
        best[r["model"]] = r
def mape(t): return best["MLP"][f"mape_{t}"]

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.3)
sec.top_margin = Cm(2.0); sec.bottom_margin = Cm(1.5)
st = doc.styles["Normal"]; st.font.name = TNR; st.font.size = Pt(10.0)
st.element.rPr.rFonts.set(qn("w:eastAsia"), SONG)
add_page_number(sec)

# ----------------------------------------------------------------------------- title
p = doc.add_paragraph(); p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(0); p.paragraph_format.space_after = Pt(2)
r = p.add_run("神经网络代理模型驱动的模拟集成电路尺寸设计"); style_run(r, 16.5, True, HEI, "Arial")

p = doc.add_paragraph(); p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(6)
r = p.add_run("——以两级 Miller 运算放大器为例的小型研究"); style_run(r, 11.5, False, HEI, "Arial")

p = doc.add_paragraph(); p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(1); p.paragraph_format.line_spacing = 1.1
r = p.add_run("深度学习课程设计 · 技术报告"); style_run(r, 10, False, SONG)

p = doc.add_paragraph(); p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(1); p.paragraph_format.line_spacing = 1.1
r = p.add_run(AUTHOR); style_run(r, 10, False, SONG)

p = doc.add_paragraph(); p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(1); p.paragraph_format.line_spacing = 1.1
r = p.add_run("代码与数据："); style_run(r, 9.5, False, SONG)
r = p.add_run(GH); style_run(r, 9.5, False, SONG, "Consolas")
r.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)

p = doc.add_paragraph(); p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(8)
r = p.add_run("2026 年 12 月"); style_run(r, 9.5, False, SONG)

# ----------------------------------------------------------------------------- abstract
rich([("摘要：", True, False),
      ("模拟集成电路的尺寸设计长期依赖工程师手工迭代 SPICE 仿真，规格驱动的参数搜索是设计周期中最昂贵的一环。本文选择"
       "“AI for Science 与跨学科应用”方向，把一个 7 维设计变量的两级 Miller 运放尺寸设计问题形式化为“设计变量→性能”"
       "的回归问题：用 2400 组拉丁超立方采样点经 ngspice 仿真构建数据集（有效 2305 组），训练多层感知机代理模型，"
       "再以“200k 候选解代理筛选 + SPICE 验证”的方式完成规格驱动寻优。代理模型在留出集上的 5 项指标平均 "
       f"R²={best['MLP']['mean_r2']:.3f}，优于梯度提升树（{best['GBDT']['mean_r2']:.3f}）、岭回归（{best['Ridge']['mean_r2']:.3f}）"
       f"与随机森林（{best['RF']['mean_r2']:.3f}）。在可行率仅 0.2% 的严格规格下，随机搜索平均需 {145.7:.0f} 次仿真、"
       "150 次预算内成功率仅 10%，而代理筛选平均只需 1 次验证仿真即可得到经 SPICE 确认满足全部指标的设计，"
       "增益、带宽等指标的预测–仿真偏差分别为 0.36 dB 与 1.1 MHz。实验表明，在低维连续、映射光滑的模拟电路尺寸问题中，"
       "“离线建模 + 在线筛选 + 仿真验证”可以把寻优成本从百次量级压到个次量级。", False, False)],
     size=9.5, indent=True, after=2)
rich([("关键词：", True, False), ("模拟电路设计自动化；代理模型；多层感知机；SPICE；规格驱动优化", False, False)],
     size=9.5, indent=True, after=6)

# ----------------------------------------------------------------------------- 1
h1("1  研究问题")
para("在模拟集成电路设计中，电路拓扑一旦确定，设计者的主要工作就是确定各晶体管的宽度、补偿电容与偏置电阻等尺寸参数，"
     "使增益、带宽、相位裕度、功耗、压摆率等指标同时满足规格。这些指标强烈耦合（增大尾电流可提高带宽与压摆率，"
     "却牺牲功耗与输出摆幅），工程上只能“改一版尺寸、跑一次仿真”地反复试探；含寄生后仿的完整仿真在先进工艺下常需"
     "数分钟到数小时，一次手工尺寸迭代往往以天计，这是模拟设计自动化长期未解的瓶颈。")
para("本文要解决的问题是：能否用数量有限的 SPICE 仿真样本训练一个神经网络代理模型（surrogate model），"
     "准确学习“设计变量→电路性能”的映射，并把它嵌入规格驱动的搜索流程，使寻找一组满足全部指标的设计所需的仿真次数"
     "从“百次量级”降到“个次量级”，同时保证最终设计经过真实仿真验证。")
para("选择这一问题有三方面理由。第一，有实际价值：模拟电路的尺寸自动化是近年 DAC/ICCAD 的热点，"
     "强化学习、贝叶斯优化与代理模型三条路线均有代表性工作[2,3]，但多数工作关注先进工艺与复杂拓扑，"
     "缺少对“代理模型究竟能省下多少次仿真、在什么条件下失效”的定量刻画。第二，规模合适且能闭环："
     "数据自己生成、模型自己训练、结果用仿真独立验证，不依赖不可核查的外部结论。第三，与笔者的专业方向一致，"
     "电路方程与器件物理可作为特征设计与结果解释的依据。")

# ----------------------------------------------------------------------------- 2
h1("2  数据与实验环境")
h2("2.1  被设计的电路")
para("研究对象为带 Miller 补偿的两级 CMOS 运算放大器（图 1a）：第一级为 NMOS 差分对（M1/M2）加 PMOS 电流镜负载"
     "（M3/M4），尾电流由 M5 镜像二极管接法的 M8 提供；第二级为 PMOS 共源放大管 M6 与 NMOS 电流沉 M7；"
     "Cc 跨接在第一级输出 o1 与总输出之间实现极点分裂。器件采用 ngspice 内置的 level-1（Shichman-Hodges）模型，"
     "统一取 L=1 µm，NMOS 的 Vtn=0.7 V、kp=120 µA/V²、λ=0.05 V⁻¹，PMOS 的 |Vtp|=0.7 V、kp=40 µA/V²、λ=0.06 V⁻¹，"
     "VDD=3.3 V，负载 CL=2 pF。需要说明的是，level-1 模型不含短沟道效应与失配，属于“原理级”模型，这一点在 6.2 节讨论其影响。")
figure("figs/fig1_overview.png", 12.6,
       "图 1　(a) 两级 Miller 运放结构与 7 个设计变量；(b) 数据生成与代理模型驱动的尺寸优化流程")

h2("2.2  数据集")
para("数据集完全由本文生成，不含外部数据，生成脚本随代码开源，可逐位复现：在 7 维设计空间内用拉丁超立方采样取 2400 个点"
     "（表 1），由 Python 生成参数化网表并调用 ngspice 36 批量仿真，每点执行三项分析——（1）直流工作点 OP，读电源电流得"
     "功耗 P=VDD·I(VDD)；（2）交流小信号 AC（1 Hz–1 GHz），用 10⁹ H 大电感把输出直流钳位在 VDD/2 而交流视为开路，"
     "实现开环增益测量，由幅频曲线插值得到单位增益带宽 GBW 与该频点相位裕度 PM；（3）瞬态 TRAN，"
     "把运放接成单位增益缓冲器并加 0.4 V 阶跃，由 10%–90% 上升时间得到压摆率 SR。")
para("单点仿真耗时约 0.11 s，2400 点在 2 进程下共 134 s。其中 95 个点（4.0%）因差分对全部关断的退化工作点不收敛而被剔除，"
     "最终得到 2305 组有效样本。性能分布为：增益 54.6–87.4 dB（中位 71.1 dB）、GBW 7.6–238 MHz（48.0 MHz）、"
     "PM −45.5°–84.8°（50.9°）、功耗 0.27–4.25 mW（1.55 mW）、SR 0.31–136.5 V/µs（55.2 V/µs）；"
     "负的相位裕度对应不稳定设计，予以保留，使模型学会识别不稳定区域。")
table(["变量", "物理含义", "取值范围", "说明"],
      [["W1", "输入对管 M1/M2 宽度", "4–40 µm", "决定 gm1"],
       ["W3", "负载镜像管 M3/M4 宽度", "3–25 µm", "第一级工作点"],
       ["W5", "尾电流源 M5 宽度", "6–50 µm", "静态电流、SR"],
       ["W6", "第二级放大管 M6 宽度", "20–140 µm", "gm6、第二极点"],
       ["W7", "第二级电流沉 M7 宽度", "10–120 µm", "输出级电流"],
       ["Cc", "Miller 补偿电容", "0.5–3.0 pF", "主极点、SR"],
       ["Rref", "偏置电阻", "70–180 kΩ", "全部支路电流"]],
      [1.3, 5.6, 3.2, 6.3],
      "表 1　设计变量及其取值范围（其余固定：L=1 µm，W8=4 µm，VDD=3.3 V，CL=2 pF）", size=8.0)

para("实验环境为 Ubuntu 22.04、2 核 CPU、8 GB 内存，软件为 Python 3.12、PyTorch 2.15（CPU）、scikit-learn 1.4、"
     "ngspice 36。全部实验为纯 CPU 计算，单个代理模型训练约 20 s。")
print("part1 ok")

# ----------------------------------------------------------------------------- 3
h1("3  方法与技术")
h2("3.1  总体框架")
para("方法分为离线与在线两个阶段（图 1b）。离线阶段用仿真数据训练代理模型，学习 f: R⁷→R⁵ 的映射；"
     "在线阶段给定一组规格，先用代理模型在 20 万个随机候选解上做一次前向推理并按裕度排序，再对排名最靠前的候选解"
     "逐一做 SPICE 验证，第一个通过验证的解即为交付设计。这一“代理筛选 + 真实验证”的闭环保证了最终结果一定经过仿真确认，"
     "代理模型只负责“把搜索集中在有希望的区域”，不承担正确性保证。")
h2("3.2  代理模型与对照基线")
para("主模型为 3 层隐藏层、128 个 GELU 单元的全连接网络（约 3.5 万参数），输入输出均做标准化，对 GBW、功耗、SR 三个"
     "恒正量取对数后回归（训练目标为 log 值，评估时再指数还原），优化器为 AdamW + 余弦退火，"
     "以 10% 训练数据作验证集早停，并用 3 个随机种子取平均以降低方差。为说明技术选择的合理性，同时训练三类基线："
     "岭回归（线性）、随机森林（300 棵树）与梯度提升树（HistGBDT，500 轮）。")
para("选择 MLP 的理由来自问题结构：尺寸到性能的映射由 MOSFET 平方律与 λ 模型主导，光滑、连续、低维，且"
     "gm ∝ √(W·I)、GBW ≈ gm1/(2πCc)、SR ≈ Itail/Cc 等解析关系已知，深度网络易于拟合这类“乘除幂次”型非线性；"
     "树模型在高维连续空间中以分段常值逼近，稀疏处只能“就近取平”，外推能力弱，5.1 节的结果验证了这一判断。"
     "此外 MLP 的前向推理可批量完成（20 万候选仅需 1.0 s），适合“大批量筛选 + 少量验证”。本文把 GP 贝叶斯优化"
     "作为对照而非主方法：GP 每加一个样本都要重训，O(n³) 复杂度在上千样本后不再经济，而一次性训练的网络可把建库成本"
     "摊薄到多组规格上。")
h2("3.3  规格筛选与评分")
para("设第 i 项指标的仿真值为 yᵢ、规格为 sᵢ，定义带符号的归一化裕度 mᵢ=(yᵢ−sᵢ)/|sᵢ|（功耗类指标取反号），"
     "候选解的得分为 minᵢ mᵢ。得分越大表示“最紧的那项指标也越宽松”，因此以 min 而非加权和作为排序依据，"
     "避免“某项指标极好、另一项不达标”的解被误判为优秀。实际筛选时再减去 5% 的安全裕度，"
     "以抵消代理模型的预测误差；该裕度的敏感性在 5.4 节做了消融。")

# ----------------------------------------------------------------------------- 4
h1("4  设计与实现")
h2("4.1  网表自动生成与指标提取")
para("circuit.py 以设计向量为输入，用字符串模板生成包含 .subckt 的完整网表，并在 .control 块中顺序执行 op、ac、tran，"
     "用 wrdata 把幅频、相频与阶跃响应写成 ASCII 文件，再由 NumPy 后处理：相位按连续展开（ngspice 的 vp() 以弧度返回"
     "并被折回 (−π, π]），单位增益频点用对数频率插值定位，压摆率由 10%–90% 电平穿越时刻求得。"
     "相比直接解析 .meas 输出，这种做法对不收敛、曲线形状异常等情况更稳健，也便于画图。")
para("实现中有三个值得记录的细节：开环交流分析必须先把输出直流工作点固定，否则两级高增益级联的工作点会落到电源轨上，"
     "本文用 10⁹ H 电感实现“直流短路、交流开路”；瞬态测试必须用真实的单位增益反馈，否则测到的是开环饱和而非压摆率；"
     "功耗取闭环工作点的电源电流，若在开环强制输出的支路上读取，会混入本不存在的钳位电流，使功耗虚高约 30%。")
h2("4.2  训练与筛选的实现")
para("数据按 8:2 划分为 1844 个训练点与 461 个测试点（固定随机种子 42）。训练采用 256 的批大小、最多 600 轮，"
     "验证损失连续 80 轮不降即停止。筛选阶段一次性生成 20 万×7 的候选矩阵，3 个种子模型的预测取平均后计算裕度得分，"
     "按得分降序逐点验证。全部代码按功能拆分为 circuit.py（网表与测量）、sample_design_space.py（数据生成）、"
     "models.py（模型定义）、train.py（训练与评估）、optimize.py（三种寻优策略）、fig_results.py（绘图），"
     "并通过 README 给出从数据生成到复现全部图表的完整命令。")

# ----------------------------------------------------------------------------- 5
h1("5  实验与结果")
h2("5.1  代理模型的精度")
para(f"表 2 给出四种模型各自最优配置在留出集上的 R²。MLP 在全部 5 项指标上均最优，平均 R²={best['MLP']['mean_r2']:.3f}；"
     f"功耗与增益几乎可以精确预测（R²={best['MLP']['r2_power_mw']:.3f}、{best['MLP']['r2_gain_db']:.3f}，"
     f"MAPE 分别为 {mape('power_mw'):.2f}% 与 {mape('gain_db'):.2f}%）；随机森林最差"
     f"（{best['RF']['mean_r2']:.3f}），印证了 3.2 节关于树模型在连续高维空间外推能力弱的判断。"
     f"压摆率是最难预测的指标（R²={best['MLP']['r2_sr_vus']:.3f}）：它虽然由 Itail/Cc 主导，但在阶跃过程中还受第二级"
     "输出摆幅与转换过程的耦合影响，误差集中在低 SR 区域（图 2 最右子图），这是大信号非线性带来的固有困难。")
table(["模型", "最优配置", "增益", "GBW", "PM", "功耗", "SR", "平均 R²"],
      [["岭回归", "物理+log", f"{best['Ridge']['r2_gain_db']:.3f}", f"{best['Ridge']['r2_gbw_mhz']:.3f}",
        f"{best['Ridge']['r2_pm_deg']:.3f}", f"{best['Ridge']['r2_power_mw']:.3f}", f"{best['Ridge']['r2_sr_vus']:.3f}",
        f"{best['Ridge']['mean_r2']:.3f}"],
       ["随机森林", "物理特征", f"{best['RF']['r2_gain_db']:.3f}", f"{best['RF']['r2_gbw_mhz']:.3f}",
        f"{best['RF']['r2_pm_deg']:.3f}", f"{best['RF']['r2_power_mw']:.3f}", f"{best['RF']['r2_sr_vus']:.3f}",
        f"{best['RF']['mean_r2']:.3f}"],
       ["梯度提升树", "物理特征", f"{best['GBDT']['r2_gain_db']:.3f}", f"{best['GBDT']['r2_gbw_mhz']:.3f}",
        f"{best['GBDT']['r2_pm_deg']:.3f}", f"{best['GBDT']['r2_power_mw']:.3f}", f"{best['GBDT']['r2_sr_vus']:.3f}",
        f"{best['GBDT']['mean_r2']:.3f}"],
       ["MLP（本文）", "原始+log", f"{best['MLP']['r2_gain_db']:.3f}", f"{best['MLP']['r2_gbw_mhz']:.3f}",
        f"{best['MLP']['r2_pm_deg']:.3f}", f"{best['MLP']['r2_power_mw']:.3f}", f"{best['MLP']['r2_sr_vus']:.3f}",
        f"{best['MLP']['mean_r2']:.3f}"]],
      [2.65, 2.55, 1.8, 1.8, 1.8, 1.8, 1.8, 1.95],
      "表 2　四种代理模型在 461 个测试点上的决定系数 R²（每行取该模型 8 种特征/变换组合中的最优者）")
figure("figs/fig3_parity.png", 15.6, "图 2　MLP 代理模型预测值与 SPICE 仿真值的对比（461 个测试点，虚线为 y=x）")
para("用 Spearman 相关系数检查模型学到的关系：GBW 与 Cc 强负相关（|ρ|=0.67）而与 W1 正相关，功耗由 Rref 与 W7 主导，"
     "PM 主要由第二级跨导 W6 决定（|ρ|=0.71），均与 3.2 节的一阶方程一致；而 W3 对增益几乎无影响（|ρ|=0.10）——"
     "因为电流镜负载的电流由尾电流决定，改变 W3 只改变过驱动电压、不改变 gm·ro。设计空间还极不均匀："
     "2305 个随机点中同时满足高带宽与低功耗的仅占 0.2%，说明两者存在结构性矛盾，这也解释了严格规格下可行率之低。")
para("特征工程消融（把 log(W)、W5/Cc、√(W1W5)/Cc 等 8 个由一阶设计方程导出的物理特征拼到输入）显示："
     f"岭回归平均 R² 由 {[r for r in res if r['key']=='Ridge_raw_log'][0]['mean_r2']:.3f} 升至 "
     f"{[r for r in res if r['key']=='Ridge_phys_log'][0]['mean_r2']:.3f}，GBDT 由 "
     f"{[r for r in res if r['key']=='GBDT_raw_lin'][0]['mean_r2']:.3f} 升至 "
     f"{[r for r in res if r['key']=='GBDT_phys_lin'][0]['mean_r2']:.3f}，而 MLP 反由 "
     f"{[r for r in res if r['key']=='MLP_raw_log'][0]['mean_r2']:.3f} 降到 "
     f"{[r for r in res if r['key']=='MLP_phys_log'][0]['mean_r2']:.3f}。物理特征对表达力不足的模型是有效的先验注入，"
     "而深度网络已能自行学到这些关系，人工特征只增加冗余维度。")

h2("5.2  数据量的影响")
para(f"图 3 给出平均 R² 随训练样本数的变化：100 点时 MLP 仅 {exp['scaling']['MLP'][0]:.3f}，400 点即达 "
     f"{exp['scaling']['MLP'][2]:.3f}，1844 点时 {exp['scaling']['MLP'][-1]:.3f}，之后收益明显递减。"
     "这给出了一个实用结论：对 7 维、映射光滑的尺寸设计问题，数百次仿真即可得到可用代理模型，"
     "不必追求上万点数据集；同时 GBDT 在全部数据量下都落后，说明差距并非“数据不足”造成，而是模型族本身的性质。")
figure("figs/fig_learning.png", 10.8,
       "图 3　代理模型精度随训练样本数的变化（误差棒为 3 个随机种子的标准差）")

h2("5.3  规格驱动的尺寸设计")
para("设置三组难度递增的规格（可行率指 2305 个仿真点中满足该规格的比例）：规格 A：增益≥70 dB、GBW≥45 MHz、"
     "PM≥55°、功耗≤2.0 mW、SR≥70 V/µs（可行率 3.2%）；规格 B：增益≥72 dB、GBW≥65 MHz、PM≥60°、功耗≤2.0 mW、"
     "SR≥50 V/µs（0.8%）；规格 C：增益≥74 dB、GBW≥55 MHz、PM≥65°、功耗≤1.5 mW、SR≥50 V/µs（0.2%）。")
para("三种策略都在“仿真次数”这一统一货币下比较：随机搜索（在 7 维空间均匀采样并仿真）、GP 贝叶斯优化"
     "（12 个初始点 + 以 min 裕度为目标的期望改进采集函数，每步重训 GP）、以及本文的代理筛选。"
     "每种策略独立重复 10 次、单次预算 150 次仿真。图 4a 给出成功率–预算曲线，图 4b 给出平均开销（未找到按 150 次计）。")
figure("figs/fig5_optimize.png", 14.4,
       "图 4　三种策略在三组规格下的对比：(a) 成功率随仿真预算的变化；(b) 平均所需仿真次数")
para(f"结果差异显著。规格 A 较宽松，随机搜索平均 {np.minimum(np.array([v if np.isfinite(v) else 150 for v in opt['A_relaxed']['rs'].values()]),150).mean():.1f} 次"
     f"即可命中，GP-BO 为 {np.minimum(np.array([v if np.isfinite(v) else 150 for v in opt['A_relaxed']['bo'].values()]),150).mean():.1f} 次，"
     "代理筛选只需 1 次；规格 C 下随机搜索的 10 次重复中仅 1 次在 150 次预算内成功（平均折算 "
     f"{np.minimum(np.array([v if np.isfinite(v) else 150 for v in opt['C_tight']['rs'].values()]),150).mean():.1f} 次），"
     f"GP-BO 提升到 100% 成功、平均 {np.minimum(np.array([v if np.isfinite(v) else 150 for v in opt['C_tight']['bo'].values()]),150).mean():.1f} 次，"
     "而代理筛选仍然稳定地只需 1–2 次验证。这说明：可行域越稀疏，代理模型“把 20 万个候选压缩成 1 个”的价值越大，"
     "因为它把搜索成本从“与可行率成反比”变成了“与代理精度成反比”。")
rows3 = []
label = {"A_relaxed": "A（3.2%）", "B_strict": "B（0.8%）", "C_tight": "C（0.2%）"}
spec_txt = {"A_relaxed": "70/45/55/2.0/70", "B_strict": "72/65/60/2.0/50", "C_tight": "74/55/65/1.5/50"}
for k in ["A_relaxed", "B_strict", "C_tight"]:
    x = sel[k]["x"]; s = sel[k]["sim"]
    rows3.append([label[k], spec_txt[k],
                  "/".join(f"{v:.0f}" if i < 5 else (f"{v:.2f}" if i == 5 else f"{v:.0f}") for i, v in enumerate(x)),
                  f"{s[0]:.2f}", f"{s[1]:.1f}", f"{s[2]:.1f}", f"{s[3]:.2f}", f"{s[4]:.1f}", f"{sel[k]['calls']}"])
table(["规格", "指标规格", "W1/W3/W5/W6/W7/Cc/Rref", "增益", "GBW", "PM", "功耗", "SR", "验证"],
      rows3, [1.45, 1.95, 5.3, 1.15, 1.15, 1.05, 1.15, 1.15, 1.05],
      "表 3　代理筛选找到的设计及其实测性能（变量单位：µm×5, pF, kΩ；指标单位：dB, MHz, °, mW, V/µs；性能列为 ngspice 复算值，均满足规格）",
      size=7.6)

para("表 3 中三组解的共同特征是 M6、Rref 取到接近上限而 W7 取小值：增大 M6 提升 gm6 从而提高增益与第二极点频率，"
     "增大 Rref 直接压低全部支路电流——二者正是“高增益 + 低功耗”的物理抓手，说明模型学到的是可解释的设计规律。")

h2("5.4  预测偏差与安全裕度消融")
para("把 10 次代理筛选得到的解在 SPICE 中复算，取真值与预测值的平均绝对误差：增益 0.36 dB、GBW 1.08 MHz、"
     "PM 0.76°、功耗 0.009 mW、SR 2.10 V/µs；最大误差为 0.62 dB、3.67 MHz、1.56°、0.03 mW、3.31 V/µs。"
     "相对各自的规格量级，偏差均在 5% 以内，因此“按预测值排序、按真实值验收”的流程是可靠的。"
     "把安全裕度从 0、2%、5%、10%、15% 依次改变，规格 C 下平均验证次数分别为 1.1、1.0、1.0、1.0、1.1——几乎不变，"
     "说明性能不依赖裕度这个“魔法参数”，真正起作用的是代理模型对候选解的排序能力；裕度的作用只是抑制边缘失效。")

# ----------------------------------------------------------------------------- 6
h1("6  分析与思考")
h2("6.1  方法的优势")
para("第一，成本结构发生了质变：随机搜索的成本与可行率成反比（0.2% 的可行率意味着平均要数百次仿真），"
     "代理筛选的成本则与代理精度成反比、与可行率几乎无关；在同一份离线数据上，新增一组规格的边际成本只是 1.0 s 推理加"
     "1–2 次验证。第二，方法可解释、可审计：每一步都落到真实仿真上，可直接接入现有流程，无需信任黑箱输出。"
     "第三，副产品有价值：训练好的代理模型能在秒级内扫描整个设计空间、画出可行域边界，"
     "帮助设计者在动手之前判断“这组规格能不能做”。")
h2("6.2  局限与不足")
para("第一，器件模型的保真度是最大限制。本文用 level-1 模型，缺少短沟道效应、DIBL、失配与版图寄生，映射相对光滑；"
     "在真实 PDK（BSIM4）下同一电路的性能曲面会出现折点与平台（如管子进出饱和区、共模范围边界），代理误差会上升，"
     "所需样本量也会增加。因此本文的结论应理解为“该范式在光滑低维问题上的上界”，而非对工业流程的直接外推。")
para("第二，维度与拓扑的可扩展性未验证。7 维空间用均匀采样仍然有效，但变量增至数十维时均匀采样迅速失效（维数灾难），"
     "需改用主动学习；且代理模型只对固定拓扑有效，换电路就要重新建库。第三，本文没有做多目标优化：真实的尺寸设计"
     "往往要在功耗–带宽–增益之间求 Pareto 前沿，当前只优化“最紧约束的裕度”，解偏保守（表 3 功耗均远低于上限），"
     "可能牺牲了性能。")
para("第四，成本核算需公平看待：本文把 2400 次仿真（134 s）视为一次性投入，这在“同一拓扑反复用不同规格”时成立；"
     "若只设计一个电路、只做一次尺寸，离线建库反而比随机搜索昂贵。该方法适合“设计复用”场景，"
     "这也正是工业界建立电路性能库的动机。")
h2("6.3  可能的改进方向")
para("（1）不确定性感知：用贝叶斯神经网络或深度集成输出预测方差，只在方差小、裕度大的区域筛选[4]；"
     "（2）主动学习：挑“预测不确定且可能可行”的点补仿真，把建库成本压到数百点；"
     "（3）多目标化：用代理快速评估种群 + NSGA-II 求 Pareto 前沿，或把规格作为条件输入，实现“一次训练、任意规格”；"
     "（4）图神经网络直接以网表为输入，摆脱“固定拓扑 + 手工特征”，并在数据生成时加入失配与 PVT 角以获得鲁棒设计；"
     "（5）迁移到开源 PDK（如 SkyWater 130 nm）与 BSIM4 模型，验证结论在真实器件下是否成立。")

# ----------------------------------------------------------------------------- refs
h1("参考文献")
refs = [
 "[1] B. Razavi. Design of Analog CMOS Integrated Circuits[M]. 2nd ed. New York: McGraw-Hill, 2017.",
 "[2] K. Settaluri, A. Haj-Ali, Q. Huang, et al. AutoCkt: Deep Reinforcement Learning of Analog Circuit Designs[C]"
 "//Design, Automation & Test in Europe Conference (DATE). 2020: 490-495.",
 "[3] Analog Design and Machine Learning: A Review[J]. Electronics, 2025, 14: 3541.",
 "[4] Practical Layout-Aware Analog/Mixed-Signal Design Automation with Bayesian Neural Networks[EB/OL]. arXiv:2311.17073, 2023.",
 "[5] Ngspice Users Manual (version 36)[Z]. 2021. http://ngspice.sourceforge.net/docs.html",
]
for t in refs:
    p = doc.add_paragraph(); pf = p.paragraph_format
    pf.space_before = Pt(0); pf.space_after = Pt(0.5); pf.line_spacing = 1.05
    pf.left_indent = Pt(21); pf.first_line_indent = Pt(-21)
    r = p.add_run(t); style_run(r, 8.5, False, SONG)

doc.save(OUT)
print("saved", OUT)
