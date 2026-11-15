# WF1 参考方法—现有实现逐项对应（2026-10-12）

## 结论与边界

这是对用户提供的 `D:\浏览器下载\精读论文.zip`、已有 WF1 代码和公开 GitHub 仓库的**溯源核查**，不是一项新实验。核查了压缩包内 Pramanik–Satish、Su 等、Zhang 等的相关方法和验证部分，以及 EXP-034、041、043、044 代码。Musznicki 的包内 PDF 是图像扫描件，本轮沿用此前全文审计记录；没有从不可读的页面猜公式。

**目前没有“文献算法按原文条件复现→同目标同数据比较→再改进”的完整闭环。** 已有的是：文献支持的部件、我们自己的 COMSOL 矩阵教师、一个低维物理逆解及两版自写时序网络。文献中的电容名称不能和本工作流 `Cx` 直接同名比较。下表把“已实现”“仅借鉴”“未实现”分开。

## 参数字典（比较前先统一）

- 本工作流 `Cx`：4+4 匝 COMSOL Maxwell C 矩阵中，原副绕组间 16 条互电容支路之和。代码 `experiment34.../run.py::totals` 第三项。它不是一般任意接线下的端口等效电容，也不是 Liu Π 型的 `Cps` 的无条件同义词。
- Pramanik–Satish：先由最初电容电流积分求隔离单绕组的**输入等效电容**，再结合**另测的对地电容**与均匀绕组公式解串联电容；不是双绕组 `Cx`。[DOI](https://doi.org/10.1109/TPWRD.2014.2305763)
- Su 等：低阶 RL/RLC 网络的参数，原文的推导模型明确忽略原副跨绕组电容；它的 `C1/C2` 不能换名为本研究 `Cx`。[DOI](https://doi.org/10.1049/cje.2019.06.008)
- Zhang 等：停机四端 VNA 导纳提取**端子网络六条 `Cij`**，再正向解释 DAB 换流。把两绕组端子各短接且指定接地/屏蔽时，四条跨绕组 `Cij` 的合量可作候选参考；但必须验证从分布节点到四端等效的映射，不能直接设为本研究的 16 支路真值。[DOI](https://doi.org/10.1109/TIE.2026.3713557)

## 一一对应表

| 环节 | 参考原文实际做法 | 我们的现有做法与代码 | 状态、关键差异 |
|---|---|---|---|
| 快沿携带信息 | Pramanik–Satish 对隔离绕组施加快冲击，积分**初始电容电流**；Cremasco 等用 PWM/快沿分析内部谐振。[Pramanik DOI](https://doi.org/10.1109/TPWRD.2014.2305763)；[Cremasco DOI](https://doi.org/10.1109/JESTPE.2021.3064702) | EXP-034 `voltage()` 生成规定 100 kHz/30°、40 ns 波形，`events()` 截同周期原副上升事件。 | **物理依据已借鉴，激励未复现。** Pramanik 是专用冲击和单绕组；我们的桥波形由理想函数规定，尚无实测自然换流及 Coss 自洽作用。 |
| 初始电荷或时段分解 | Pramanik–Satish：积分仅限电容部分，到电感/振荡开始即止；Su：方波放电段一阶 RL、阻尼段二阶 RLC，再拟合。[Pramanik DOI](https://doi.org/10.1109/TPWRD.2014.2305763)；[Su DOI](https://doi.org/10.1049/cje.2019.06.008) | EXP-034 用固定约 −0.35 至 +0.45 μs 事件窗并去掉前 30 点均值；EXP-041/044 对整窗特征做逆解/回归。 | **没有实现原文分段估计器。** 我们尚未自动标出“初始纯电容段”或复现 Su 的 RL/RLC+PSO 步骤；不能把 EXP-044 称为 Su 改进版。 |
| 周期/时频表示 | Gómez-Luna 的瞬态在线频响使用 CWT；传统 FRA/傅里叶作为对照。[Part I DOI](https://doi.org/10.1109/TPWRD.2013.2262058)；[Part II DOI](https://doi.org/10.1109/TPWRD.2013.2295377) | EXP-034 `features()` 比较周期 FFT、双事件时域、Morlet CWT；检查同事件 FFT/时域范数等价。 | **方法族对照已做，不是原文复现。** 原文的输出是在线频响，我们输出低维电容目标；EXP-044 只用两处边沿，没有周期分支或联合估计。 |
| 电容拓扑/目标 | Zhang 等是四端六条 `Cij`，用 VNA 的 `Im(Yij)` 拟合；Su 使用简化双绕组 RLC 且推导时忽略跨绕组电容。[Zhang DOI](https://doi.org/10.1109/TIE.2026.3713557)；[Su DOI](https://doi.org/10.1049/cje.2019.06.008) | EXP-034 `load_device()` 从 COMSOL C 矩阵归纳三个电容组；`response()` 保留分布节点并求端口响应；EXP-041 只报告 `Cx`。 | **本研究自己的参数化，不是这两篇的拓扑复制。** `Cx` 目标需独立参考或证明端子等效映射。 |
| 估计算法 | Su 用 PSO 拟合一阶指数及二阶衰减振荡；Pramanik 用面积和解析关系，均未用神经网络。[Su DOI](https://doi.org/10.1049/cje.2019.06.008)；[Pramanik DOI](https://doi.org/10.1109/TPWRD.2014.2305763) | EXP-034 `fit()` 对五个对数尺度做有限差分 Jacobian 和迭代最小二乘；EXP-041 只取第三维 `Cx`。 | **我们的算法，不是论文算法复现。** 它还使用被测 COMSOL 器件的完整标称 C/L 矩阵；这比一个仅靠四端测量的未知器件在线系统拥有更强先验。 |
| 信息量/拒识 | 上述电容论文主要报告拟合及独立测量一致性，不能替我们证明单工况目标可辨。 | EXP-041 `physics_basis()` 将 `Cx` 灵敏度从另外四列投影并算名义 Fisher 标量；预设门槛的测试例全部被接受。 | **本研究拟发展的理论环节，但拒识未获验证。** 未纳入所有传感器、器件和地回路干扰时，数值 Fisher 不是完整置信区间。 |
| 神经网络 | [InceptionTime](https://github.com/hfawaz/InceptionTime) 原仓库面向时序**分类**；[tsai/InceptionTimePlus](https://github.com/timeseriesAI/tsai/blob/main/tsai/models/InceptionTimePlus.py) 提供时序回归实现。 | EXP-043 自写小 CNN；EXP-044 `InceptionBlock` 借鉴多尺度卷积、池化和残差，自写回归头直接估 `Cx`。 | **架构借鉴，不是官方代码/训练协议复现。** EXP-044 匹配合成数据优于小 CNN，但不如物理估计；不能称“文献网络在电容任务上已被击败或改进”。 |
| DAB 实物与独立参考 | Zhang 等先停机四端 VNA 提 `Cij`、测 DAB 高频换流电流、以电路模型做正向响应验证；同时显式考虑 Coss 和测量链。[DOI](https://doi.org/10.1109/TIE.2026.3713557) | EXP-034/041 端口波形由相同 COMSOL 矩阵网络教师合成；EXP-044 继续使用该教师。 | **尚未做到。** 没有原始实测四端同步波形、独立 VNA/电容参考，也没有第二个独立瞬态教师；现有端口拟合不能充当 `Cx` 真值验证。 |
| 其他 GitHub 工程 | [FEMMT](https://upb-lea.github.io/FEM_Magnetics_Toolbox/intro.html) 有独立二维静电模型；[SQY DAB 参数估计](https://github.com/SQY2021/Estimation_IEEE-TIE) 关注非理想 DAB 的稳态参数估计；[TS-Extrinsic-Regression](https://github.com/ChangWeiTan/TS-Extrinsic-Regression) 是通用时序回归基线。 | 已在方法方案中定位，但 EXP-044 的 `run.py` 只导入我们自己的 EXP-043/041/034 代码。 | **未接入、未复现。** 不应以“GitHub 工程联合验证”描述现有结果。 |

## 可成立的论文方法组合（不是已完成结果）

1. **观测与参考沿 Zhang 路线**：正常 DAB 工况同步记录实际四端电压/电流；停机四端 VNA/短接绕组间电容作独立参考，先验证与 `Cx` 的映射。真实波形而非规定桥臂错时是在线输入。
2. **从 Pramanik/Su 保留可检验的时间结构**：只将“初始电容段”“放电/阻尼段”作为事件分段和低复杂度响应基线。原文输出不是 `Cx`，因此需报告其原始等效量和响应误差；若额外假设可把该量映射到 `Cx`，必须单列假设并验证，不可直接给同名误差排名。
3. **我们的差异点**：同一单工况的单沿、双自然沿、完整周期使用同一个冻结 `Cx` 定义；用目标条件信息检查是否真的可辨，再由物理估计或网络估计并给拒识。时域与其 FFT 不重复计权。网络若加入，只在与物理法相同输入、同一盲测器件上比较误差和错误接受率。

## 目前无法称作“完成复现—改进”的三个阻断项

1. 文献最近邻没有在相同接线下、从一个自然 DAB 工况的端口波形直接估计上述 16 支路总和 `Cx`。所以不能选一篇现成方法仅改网络头就声称公平直接比较。
2. 现有测试器件 g10/g11 已参与 EXP-043/044 开发评估；后续继续调参不能再称独立盲测。
3. 当前数字教师用器件的完整标称 COMSOL C/L 构建估计器，没有第二种教师或实测原始波形/独立电容参考。论文里不能把这写成“未知器件无需离线信息的在线辨识”。

**下一次只做一个可判定闭环**：先拿到与本研究 `Cx` 可证明对应的独立参考及同一实物的自然 DAB 原始波形；在此之前若做软件基线，只能把 Su/Pramanik 的分段量称作“响应或等效量基线”，不能伪造 `Cx` 精度。此判断沿用 [`WF1_LITERATURE_ALIGNED_NEXT_EXPERIMENT_20261012.md`](WF1_LITERATURE_ALIGNED_NEXT_EXPERIMENT_20261012.md) 的参数与验证边界。

## 核查来源

- 用户 PDF 包：`D:\浏览器下载\精读论文.zip`，本轮只读，重点核查 Pramanik–Satish 2014 Section III–VI；Su 等 2019 Section II–IV；Zhang 等 2026 Section II–IV 和 Appendix。未替换或改写原文。
- 代码：`../experiment34_comsol_edge_physical_identification_20260928/run.py`、`../experiment41_wf1_cx_neural_20261012/run.py`、`../experiment43_wf1_direct_waveform_cx_20261012/run.py`、`../experiment44_wf1_inception_regression_20261012/run.py`。仅核对现有实现，没有重跑任何实验。
- 开源仓库：以上直接链接为官方仓库或项目页；结构/任务范围已核对，未下载第三方源码进入本工作区。

本报告由 AI 辅助完成；“哪一步算本研究贡献”是待同行评议的研究主张，不是已获新颖性确认。
