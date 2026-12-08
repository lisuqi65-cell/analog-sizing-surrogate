# 神经网络代理模型驱动的模拟集成电路尺寸设计

深度学习课程设计（2026 秋）配套代码与数据。

以带 Miller 补偿的两级 CMOS 运算放大器为对象，把"设计变量 → 电路性能"的映射用多层感知机（MLP）代理模型学习出来，
再用**"20 万候选解代理筛选 + SPICE 验证"**的流程完成规格驱动的尺寸设计。
最终目标是：把寻找一组满足全部规格的设计所需的仿真次数，从百次量级降到个次量级。

## 主要内容

| 环节 | 说明 |
|---|---|
| 电路 | 两级 Miller 运放，7 个设计变量（W1/W3/W5/W6/W7/Cc/Rref），level-1 器件模型，VDD=3.3 V，CL=2 pF |
| 数据 | 拉丁超立方采样 2400 点，ngspice 36 批量仿真 OP/AC/TRAN，有效样本 2305 组（95 点不收敛剔除） |
| 代理模型 | 3×128 GELU 的 MLP（PyTorch，CPU）＋ Ridge / RandomForest / HistGBDT 基线 |
| 结果 | MLP 在 461 个测试点上 5 项指标平均 R²=0.983；严格规格下代理筛选平均 1 次 SPICE 验证即命中 |

## 目录结构

```
├── src/
│   ├── circuit.py              # 网表生成、ngspice 调用、指标提取（增益/GBW/PM/功耗/压摆率）
│   ├── sample_design_space.py  # LHS 采样 + 多进程仿真 → data/dataset_raw.csv
│   ├── models.py               # MLP、物理特征、基线模型定义
│   ├── train.py                # 四类模型 × 特征/目标变换的对比实验 → results/model_comparison.json
│   ├── experiments.py          # 学习曲线、可行域分类的查准/查全
│   ├── optimize.py             # 随机搜索 / GP-BO / 代理筛选三种寻优策略（以 SPICE 次数计成本）
│   ├── margin_sweep.py         # 安全裕度消融
│   ├── fig_overview.py         # 图 1：结构框图与流程
│   ├── fig_results.py          # 图 2–4：预测-仿真对比、学习曲线、寻优对比
│   └── gen_report.py           # 生成 Word 技术报告（数据全部从 results/ 读取）
├── data/dataset_raw.csv        # 2305 组有效样本
├── results/                    # 各实验的原始结果（json/npz）
├── figs/                       # 报告插图
└── 深度学习课程设计技术报告.docx
```

## 环境

- Ubuntu 22.04，Python 3.12，2 核 CPU（全部实验为纯 CPU 计算）
- `ngspice` 36（`sudo apt-get install ngspice`）
- `pip install -r requirements.txt`

## 复现

```bash
# 1) 生成数据集（2400 点，约 2 分钟 / 2 进程）
python3 src/sample_design_space.py 2400

# 2) 训练并对比四种代理模型（约 1 分钟）
python3 src/train.py

# 3) 学习曲线与可行域分类分析
python3 src/experiments.py

# 4) 三种寻优策略的对比（约 7 分钟，含约 1.2 万次 SPICE 仿真）
python3 src/optimize.py

# 5) 安全裕度消融
python3 src/margin_sweep.py

# 6) 出图
python3 src/fig_overview.py && python3 src/fig_results.py
```

## 关键实现说明

1. **开环交流分析的工作点**：两级高增益级联直接开环仿真会让输出落到电源轨，故用 10⁹ H 大电感把输出直流钳位在 VDD/2
   （直流短路、交流开路），再叠加 ±0.5 V 差分交流激励测量增益、GBW 与相位裕度。
2. **压摆率**：把运放接成真实的单位增益缓冲器，加 0.4 V 阶跃，取 10%–90% 上升时间；开环仿真测到的是饱和而非压摆率。
3. **功耗**：取闭环工作点的电源电流。若在开环强制输出的支路上读取，会混入钳位电流，使功耗虚高约 30%。
4. **相位**：ngspice 的 `vp()` 以弧度返回并折回 (−π, π]，需连续展开后再计算相位裕度。
5. **代理筛选评分**：`min_i (y_i − s_i)/|s_i|`（功耗类取反），即以"最紧的那项指标"排序，并预留 5% 安全裕度。

## 引用与致谢

- 器件模型与指标定义参考 B. Razavi, *Design of Analog CMOS Integrated Circuits*, 2nd ed., 2017。
- "代理模型 + 仿真验证"的自动化尺寸设计思路参考 AutoCkt（DATE 2020）等工作，详见报告参考文献。
- 全部代码与数据为本课程设计自行实现，未直接复制任何第三方代码库。

## License

MIT
