# 工作流 B 总报告：正常 DAB PWM 下的四端共/差模电容表示与跨工况共模电流预测

**整理日期：2026-10-29。** 本报告把 LAB37–LAB44 及论文任务书的几次分散验收合并为一条证据链。研究对象是**四端子、六系数能量等效电容模型**；不是工作流 A 的经典 `Cp,Cs,Cps` 三电容真值恢复，也不是逐匝空间反演。本文档不新增仿真，也不修改当前 IEEE LaTeX 初稿。

## 一页结论

**我们已经做成的事：**在一套 100 kHz 闭环 DAB＋56 匝分布 R/L/C 数值平台上，用 H0 正常 PWM 周期的四端电压、四端电流辨识一次低阶模型。固定所得六系数后，在副边母线升高 10% 的 H2 和功率流反转的 H3 中，仅给模型输入该工况的四端电压，即可预测原、副边端口共模电流。在预定 0.1–2.0 MHz 离散谐波带，两侧聚合复谱误差分别是 H2 **6.25%/5.56%**、H3 **6.47%/5.66%**。这证明的是**同一个数值教师上的有限频带、给定电压的跨工况电流预测**，不是实物在线精度。[统一 24 行结果表](../LAB43_CM_POWER_CONDITION_20261028/B_CROSS_CONDITION_RESULTS.csv)可复核全部数值。

**同样重要的比较：**一个三系数对称 CM/DM 电容支路在同一 H0 数据上辨识，并按相同规则预测 H2/H3。我们已证明其端口电容矩阵与 [Østergaard 等人 2020 年 Fig. 4 的电容支路](https://findresearcher.sdu.dk/ws/portalfiles/portal/183171243/A_new_transformer_model_with_separate_common_mode_and_differential_mode_capacitance_IEEE_PDF_eXpress_approved_2.pdf)严格同形；但没有复现该文的磁路及离线阻抗提取。六系数在 H2/H3 的原边略好，三系数在副边略好。因此**跨工况预测成立，六系数全面优于已有模型不成立**。[拓扑与 Fisher 审计](REPORT.md)给出等价证明和计算。

**本轮任务书验收：**H2/H3 新工况、冻结预测、一个已发表电容拓扑的同条件对照、Figure A/B/C、文献笔记、论文重构提案及来源/协议文件已完成。它的停止点是“先出验证结果和重构方案”，并不包括全文改写或硬件验证。论文现在有一条可写的数值主线，但还不是可投稿定稿。

## 1. 为什么做这个任务，究竟要预测什么

DAB 运行中的桥臂电压会通过变压器的绕组间及绕组内寄生电容产生高频端口电流。我们希望得到一个比 56 匝完整网络小得多、又能从**正常 PWM**端口记录中求出的表示，用它检查另一运行点下的变压器端口共模电流，而不必对每个工况重新拟合或重跑分布网络。这里的工程输出是**变压器端口的共模电流频谱**，不是保护地电流、整机传导 EMI 数值或共模抑制控制效果。

每侧两根绕组引线电流都定义为“由桥流入变压器”为正。于是

\[
i_{\mathrm{CM},p}=i_{p+}+i_{p-},\qquad
i_{\mathrm{CM},s}=i_{s+}+i_{s-}.
\]

这解释了为什么只测两根正端电流会漏掉信息：端口共模量本来就是每侧两根线的**和**，而四路电流也消除了当前六系数设计矩阵中的一个精确零方向。[LAB37](../LAB37_CM_DM_56T_CROSSVALIDATION_20261026/REPORT.md)先发现两电流秩亏；[LAB38](../LAB38_FOUR_CURRENT_DAB_20261026/REPORT.md)实际从 Simulink 导出了四路仿真电流，验证六列满秩。实机能否以足够带宽和相位精度同步测到四路，尚未验证。

![Figure A：DAB 四端测量平面与三模态能量模型](figures/figure_A_DAB_CM_DM_model.png)

## 2. 模型和估计器到底如何工作

设四端电压为 \(\boldsymbol v=[v_{p+},v_{p-},v_{s+},v_{s-}]^\mathsf T\)。将它变换为三个不受整体共同电位平移影响的模式：

\[
\boldsymbol u=T\boldsymbol v=[d_p,d_s,c]^\mathsf T,
\quad d_p=v_{p+}-v_{p-},\quad d_s=v_{s+}-v_{s-},
\quad c=\frac{v_{p+}+v_{p-}-v_{s+}-v_{s-}}{2}.
\]

模态电容能量为 \(W=\boldsymbol u^\mathsf T M\boldsymbol u/2\)，其中 \(M=M^\mathsf T\) 有六个独立系数：三个对角项及三个 CM/DM 耦合项。相应四端电容电流是 \(\boldsymbol i_C=T^\mathsf T M T\dot{\boldsymbol v}\)。在本次数值估计中，已给定教师网络的磁参数和对地背景；把各谐波观测电流减去这两项，再用正常 PWM 的 h1–20 对六个系数做普通最小二乘。三系数对照把 \(M\) 的非对角项置零，其余步骤完全相同。完整方程、测量方向和 FFT/评分规则见[冻结协议](B_CROSS_CONDITION_PROTOCOL.md)与[评分代码](../LAB43_CM_POWER_CONDITION_20261028/score_power2.py)。

**输入与保留：**H0 是最后一个 10 µs 周期，5 ns 等间隔，共 2000 个周期内样本；从该周期取 100 kHz 至 2 MHz 的 h1–20 复谐波。四端电压和四端电流参与 H0 求参；56 匝教师电容真值、H1/H2/H3 的电流不交给估计器。H1/H2/H3 预测时各自的**四端实际电压**可以输入，电流仅用于最后打分。这是“给定电压后的条件预测”，不是事先预测闭环桥波形。[工作与数据版本审计](B_EXISTING_WORK_AUDIT.md)保留波形及模型哈希。

**六系数和三系数的物理关系：**[Østergaard 等人](https://findresearcher.sdu.dk/ws/portalfiles/portal/183171243/A_new_transformer_model_with_separate_common_mode_and_differential_mode_capacitance_IEEE_PDF_eXpress_approved_2.pdf)将 \(C_1\) 跨原边差模、\(C_2\) 跨副边差模、\(C_{12}\) 跨两侧理想半绕组中点。因此它的电容能量恰为

\[
W_{\rm sym}=\frac12(C_1d_p^2+C_2d_s^2+C_{12}c^2),\qquad
M_{\rm sym}=\operatorname{diag}(C_1,C_2,C_{12}).
\]

已运行的三系数对照正是这一**电容支路拓扑**，端口矩阵逐项比较最大差值为 **0 pF**。H0 同数据拟合得到 \((C_1,C_2,C_{12})=(6.3245,3.2629,127.6194)\,\mathrm{pF}\)。这不是该论文整套离线提取方法的复现，更不能把它改名为 Lu/Liu 的非对称 `Cp,Cs,Cps` 模型。[LAB44 脚本及原始 JSON](audit_results.json)可复算此映射。

## 3. 一次训练、三个运行变化：实际数值

| 工况 | 证据等级与变化 | 原边六系数 / 对称三系数 | 副边六系数 / 对称三系数 |
|---|---|---:|---:|
| H1 | 副边母线 −10%；开发阶段证据 | 6.18% / 6.59% | 5.45% / 5.96% |
| H2 | 副边母线 +10%；冻结测试 | **6.25% / 6.67%** | 5.56% / **5.15%** |
| H3 | 控制器功率命令改变，功率流反转；冻结测试 | **6.47% / 6.64%** | 5.66% / **5.32%** |

表中每个值都是 0.1–2.0 MHz 全部 h1–20 的**聚合复谱**误差 \(\|\hat I_{\rm CM}-I_{\rm CM}\|_2/\|I_{\rm CM}\|_2\)，不是“每个频点都只有这么大误差”。H2 原边的 6.25% 对应绝对误差 **0.4066 mA**、参考谱范数 **6.5035 mA**；副边 5.56% 对应 **0.2442/4.3921 mA**。H3 对应原边 **0.5174/7.9942 mA**、副边 **0.3060/5.4056 mA**。1.1–2.0 MHz 子带和其他模型的绝对量也全部在[统一结果 CSV](../LAB43_CM_POWER_CONDITION_20261028/B_CROSS_CONDITION_RESULTS.csv)，没有只挑好看的几个谐波。

H2、H3 相对 H0 的四端电压 h1–40 复谱变化分别为 **6.88%**、**25.25%**。H3 还呈现约 +91.67/−89.95 W 的原/副边平均端口功率，而 H0 为 −64.67/+66.71 W，说明功率流方向确实变了。H3 最后相邻两个周期的最大通道漂移 **3.51%**，低于先前使用的 5% 近周期检查线，但不能称严格稳态。[H2 原始报告](../LAB42_CM_PAPER_PLAN_AUDIT_20261028/REPORT.md)、[H3 原始报告](../LAB43_CM_POWER_CONDITION_20261028/REPORT.md)分别给出日志、原始波形和成功标记。H1 先前参与选择研究频带和叙事，因此**不能**与 H2/H3 同等称为盲测试。

![Figure B：H2/H3 双侧共模谐波幅值，全部 h1–20](../LAB43_CM_POWER_CONDITION_20261028/figures/figure_B_cross_condition_CM_spectra.png)

![Figure C：复谱误差及绝对误差；H1 带星号表示开发证据](../LAB43_CM_POWER_CONDITION_20261028/figures/figure_C_model_ablation.png)

Figure B 是**幅值**对照，看不出相位差；Figure C 和上表使用复数频谱作评分。三张图均提供可编辑 PDF/SVG 和高分辨率 TIFF，图源与视觉核查见 [Figure A QA](FIGURE_A_QA.md)和[Figure B/C QA](../LAB43_CM_POWER_CONDITION_20261028/FIGURE_QA.md)。

## 4. 验收究竟通过了什么、没有通过什么

**通过：**四路仿真电流使本次数值六系列满秩；H0 一次求参后的参数在 H2/H3 完全冻结；在目标 0.1–2.0 MHz 带，给定新四端电压，模型能预测两侧共模复谱至约 5–7% 聚合误差；三系数已发表电容拓扑对照满足同数据、同背景和同评分。LAB43 的 24 行汇总与三个结果 JSON 逐项核对为 **0 个不匹配**。

**未通过或未证：**六系数对三系数的收益不一致——H2/H3 原边只改善约 0.41/0.17 个百分点，副边反而差约 0.41/0.34 个百分点；不能写“六项耦合全面提升预测”。LAB38 原定的更严苛参数/留频关口也失败：相对于低频电位映射定义的参考，\(C_x\) 和 \(C_{d1}\) 偏差分别约 **16.28%**、**14.39%**，h21–40 电容增量误差约 **21.85%**。在新工况下，h21–40 共模误差明显升高（H3 六系数原/副边 **41.85%/34.31%**）。因此不能把 0.1–2.0 MHz 的有限结果延伸到 4 MHz，也不能说六个内部真实电容已恢复。[LAB38](../LAB38_FOUR_CURRENT_DAB_20261026/REPORT.md)和[LAB43](../LAB43_CM_POWER_CONDITION_20261028/REPORT.md)保留了这些否定结果。

**Fisher 小规模核查的结论：**在 h1–20、四电流、六矩阵系数统一 pF 尺度、相同通道噪声且磁/地背景固定的假设下，H0 的 \(J^TJ\) 前三信息方向与 \((C_x,C_{d1},C_{d2})\) 的局部方向之间有一个约 **89.05°** 的主夹角；\(C_x\) 方向投影到前三信息方向的能量比例仅 **0.00027**。H2/H3 也出现约 89° 的最大夹角。这说明当前数据**不支持**“Fisher 主方向恰好就是三个能量电容”这一更强的理论故事。Fisher 仍可用于解释测量秩和条件性；本次没有实测传感器噪声矩阵，也未投影未知磁/地/增益干扰参数，不能把该方向审计称为实物置信区间。[原始信息谱与梯度](audit_results.json)可复查。

## 5. 论文价值、文献关系和下一步

现阶段最稳的论文故事是：**一个正常 PWM 数据辨识的低阶能量一致端口模型，在冻结参数后，能跨不同母线和功率流状态预测两侧共模电流。** 贡献落在“可测端口配置＋条件可辨识性分析＋冻结跨工况预测协议”的具体组合，不落在“首次定义 CM/DM”“首次写出六系数矩阵”或“Fisher 发明了新电容”。[Østergaard 等人](https://findresearcher.sdu.dk/ws/portalfiles/portal/183171243/A_new_transformer_model_with_separate_common_mode_and_differential_mode_capacitance_IEEE_PDF_eXpress_approved_2.pdf)已经提出对称 CM/DM 电容模型；[Fu 等人 2025](https://castjournals.cast.org.cn/joweb/dldzjs/EN/1148364772174721033)已围绕共模响应建立宽频模型和测量验证。其他四篇对标文献在当前笔记中仅核到摘要/元数据，未冒充全文审读，见[文献与叙事对标](../LAB43_CM_POWER_CONDITION_20261028/B_PAPER_STORYTELLING_NOTES.md)。

这套结果足够支撑**一篇数值方法论文的核心结果章节草案**，还不足以声称真机在线辨识或提出可直接用于共模抑制的控制器。全部 H0–H3 共用同一 56 匝教师、同一固定磁/地背景；真实绕组端部、外部杂散、传感器带宽/延迟、接地回路和样机误差都没有进入此次验证。发表层面的下一项关键证据，应是样机上可校准的四端同步电压/四端同步电流记录，再做一次“正常工况求参→冻结→另一工况预测”的对照。若短期没有这套实物通道，应把论文主张明确限定为数值方法验证，先由作者确定期刊及证据门槛，而不是再堆算法模块。

任务书的[贡献导向论文重构提案](../LAB43_CM_POWER_CONDITION_20261028/B_POSITIVE_STORYLINE_PROPOSAL.md)已完成，但原 IEEE 初稿**尚未改写**。这是任务书指定的停止点；不能把“任务书执行完成”误读为“论文可立即投稿”。

## 6. 一张文件导航表

| 如果你要看…… | 从这里开始 |
|---|---|
| 最短结论、全部验收状态 | 本报告与 [B 阶段报告](../LAB43_CM_POWER_CONDITION_20261028/B_STAGE_REPORT.md) |
| 原始模型、四路仿真电流、H0 求参 | [LAB38 报告](../LAB38_FOUR_CURRENT_DAB_20261026/REPORT.md) |
| H2/H3 的仿真设置、日志和原始 CSV/MAT | [LAB42](../LAB42_CM_PAPER_PLAN_AUDIT_20261028/REPORT.md)、[LAB43](../LAB43_CM_POWER_CONDITION_20261028/REPORT.md) |
| 精确数值和三系数对照 | [24 行 CSV](../LAB43_CM_POWER_CONDITION_20261028/B_CROSS_CONDITION_RESULTS.csv)、[拓扑/Fisher JSON](audit_results.json) |
| 图 A/B/C | [A](figures/figure_A_DAB_CM_DM_model.pdf)、[B](../LAB43_CM_POWER_CONDITION_20261028/figures/figure_B_cross_condition_CM_spectra.pdf)、[C](../LAB43_CM_POWER_CONDITION_20261028/figures/figure_C_model_ablation.pdf) |
| 下一版论文该怎么写 | [论文重构提案](../LAB43_CM_POWER_CONDITION_20261028/B_POSITIVE_STORYLINE_PROPOSAL.md) |

**复现状态：**本次是对已保存的 LAB38/40/42/43 结果进行统一审计和报告整理，LAB44 拓扑/信息脚本已运行并生成 JSON；没有重新运行 MATLAB DAB 或 COMSOL，也没有做硬件实验。每个工况是一条确定性数值记录，h1–20 的多个谐波不是独立样本，不能据此给出统计置信区间或显著性。
