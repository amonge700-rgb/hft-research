# 高频变压器实验总索引

## 2026-12 DAB 开关频率与选频

[LAB82B–84 综合报告](experiments/dab_pwm_frequency_comparison_20261203/REPORT.md)：20／50／100 kHz IW 闭环、独立电压回放、六系数 Goal-EIG 与测量门槛；三电容等样点选沿另列。原始波形和论文草稿未公开。

## 2026-11 最新验证

[LAB77–80 正常 DAB 时频交叉验证](experiments/normal_dab_time_frequency_validation_20261123/README.md) · [当前状态与测量计划](docs/NORMAL_DAB_3C_STATUS_20261128.md)

## 当前命名分类

现在以[研究主题导航](research_tracks/README.md)为主，不再用 `WF1/WF2/WF3` 作为仓库现行分类：

- [正常 DAB 三电容辨识](research_tracks/normal_dab_three_capacitance_identification/OVERVIEW.md)
- [六系数四端口电流建模](research_tracks/six_coordinate_port_current_modeling/OVERVIEW.md)
- [逐匝电磁正向建模](research_tracks/turn_level_electromagnetic_forward_modeling/OVERVIEW.md)
- [内部状态反演与学习](research_tracks/internal_state_inverse_modeling/OVERVIEW.md)

历史段落中的 `WF1/WF3/工作流B` 是原实验身份和当时记录，不代表新的目录结构。全量入口覆盖与缺口核查见[实验报告审计](docs/EXPERIMENT_REPORT_AUDIT_20261115.md)。

## 2026-11-15公开同步入口

- [同步范围、文件清单和保留本地的材料](docs/PUBLIC_SYNC_20261115.md)。论文草稿保持本地，代码与研究报告公开。
- [经典三电容路线当前状态](docs/NORMAL_DAB_3C_STATUS_20261115.md)。
- [六系数IW同背景端口电流预测](experiments/workflow1_port_online_identification_20260923/LAB51_TOTAL_PORT_CURRENT_20261105/REPORT.md)。
- [LAB60–LAB69等根目录近期实验归档](experiments/latest_workspace_runs_20261115/README.md)，包括最新失败结果及虚拟标定，不混作实物验证。

以下是保留的历史节点记录；对应日期之后的行动顺序以各路线最新状态为准。

WF1 经典三电容自然事件辨识（2026-10-27）：[LAB-041](experiments/workflow1_port_online_identification_20260923/LAB41_CLASSIC_3C_NATURAL_EVENT_20261027/REPORT.md)复用 T1 正常 100 kHz DAB 波形，完成单沿电荷/逐点/状态融合、多事件去重固定预算、100 个配对噪声种子及漏感、电阻、错时、带宽最小鲁棒性对照。单沿积分秩 2，逐点与联合窗秩 3；E1–E6 不增加秩，E5 主要通过边沿密度将 0.25 mA 噪声最大参数误差 P95 降至 0.0542%。多窗方法把 ±2% 漏感错设的最坏参数误差从 25.15% 降至约 1.3%，但留出总电流、1–10 ns 错时和 5–50 MHz 电流带宽均未稳定优于整周期 M1，Gate B 不通过。未进入新的宽频/CWT 大实验，实物测量链和连续可信频带仍未闭合。

WF1 信息/CNN 复杂教师对照（2026-10-20）：[LAB-032](experiments/workflow1_port_online_identification_20260923/LAB32_INFO_CNN_20261020/REPORT.md)以七个修正 4+4 匝 COMSOL 几何训练/留出及实验室 56 匝强域外器件，固定 MathWorks R21a 单向电压回放，比较全/低频/EIG 物理 LS、直接 CNN 与物理+CNN。未见 4+4 几何物理法最大三电容误差 0.020–0.046%；56 匝固定低 20 谐波对 100 kHz 数值参考误差 3.17%，但 5–10 MHz 电流外推误差 127%；训练族 EIG 频点误差 43.67%，直接 CNN 数值拒识，混合 CNN 误差 582%。信息/CNN 未解决这次结构失配；磁侧仅 100 kHz 场求解、无闭环或独立实测，不能声称在线成功。下一步先核查 56 匝 1–10 MHz 场锚点与线圈顺序，不事后调频/调网掩盖失败。

WF1 实验室 56 匝接入（2026-10-20）：[LAB-030](experiments/workflow1_port_online_identification_20260923/LAB30_COMSOL_MF56_MATRIX_REPORT_20261020.md)重新从 COMSOL 100 kHz 磁场模型获得被动、互易的 56×56 `R/L`，替代不能直接用的旧 MAT；[LAB-031](experiments/workflow1_port_online_identification_20260923/LAB31_IW56_DAB_LINK_20261020/REPORT.md)将完整电容/磁矩阵编译并接入 MathWorks R21a 副本，但闭环运行 13 分钟、>8 GB 未产出端口样本而停止。归档 R21a 电压的单向回放成功产出约 4 A 端口电流，但 0–5 MHz 三电容拟合明显失败（最大相对误差 145%），5–10 MHz 留出电容电流误差 100.5%。磁侧只有 100 kHz 场锚点，不能据 MHz 外推判定实物。闭环未打通、在线辨识未完成；下一步只接入经过频响核对的被动低阶端口实现重跑同一 DAB，不把单向结果冒充闭环。

WF3 八匝任务（2026-10-16）：[EXP-059](experiments/experiment59_wf3_shared_turn_localization_20261016/REPORT.md)已实际补六个 COMSOL 端点、以共享节点头训练八位置任务。512 个变化例命中 257（50.20%），健康误报 0/64；镜像组事后命中 505/512，尚不能唯一定位。净位移电流平均 NRMSE 3.08277%→1.79851%，不构成全内部状态恢复成功。单种子/同几何、八派生反射端点；非迁移增益或实机证明。下一主动作是保持数据不变，改为镜像竞争假设读出与物理一致性重评分/拒绝唯一定位，不改 WF1。

WF3 直接任务训练（2026-10-16）：[EXP-058](experiments/experiment58_wf3_pretrained_task_20261016/REPORT.md)已按用户要求直接训练真实预训练 GNN，而非继续接口验证。七已知候选的 512/128/256 族内幅度/噪声样本，测试识别 256/256、健康误更新 0/40；变化坐标平均误差 0.00604，内部净位移电流平均 NRMSE 2.40494%→0.02754%，CUDA 训练 22.2s。现有教师凸矩阵插值/单几何/DAB 单向重放；不是任意逐匝定位、跨几何泛化或迁移优势证明。模型和逐例结果已保存；下一步直接扩展位置任务与逐匝共享读出，不加兼容性前置门槛。

WF3 预训练迁移入口（2026-10-16）：用户确认沿用现有 COMSOL 受控基准与 WF1 DAB 数据、以 GNN 增益为中心；具体器件材料另阶段处理。[EXP-057](experiments/experiment57_wf3_pretrained_transfer_20261016/REPORT.md)真实加载 Circuit-GNN 作者图骨干（4 层、2,652,800 参数，所选骨干 100% 匹配），健康 HFT/约 70 kHz DAB 重放输入与适配梯度通过。无目标任务训练、定位/样本效率结果，不是实机或闭环 DAB 认证；DeepGEN 入口需登录未取得权重，备选再分发许可待核。下一步为同骨干随机/预训练冻结/预训练微调的固定目标数据配对先导，不再让 PQ40/40 资料补齐阻塞当前 GNN 方法研究，不改 WF1。

WF3 高频基准规格进展（2026-10-15）：[参数护照与物理/PWM 验收合同](literature/pq4040_reference_20261013/HFT_VALIDATION_CONTRACT_20261015.md)已制定，受控候选 HFT-PQ4040-N87-P8S8-v0 的名义排布与解析量级核查通过；不是新仿真成功或教师认证。下一步为闭合磁路 COMSOL 几何与低场磁侧预检查，之后按材料/场—电路/带载 PWM 门槛推进，不再复现任氏电力模型。

WF3 当前主线入口（2026-10-15）：[高频变主线恢复检查点](docs/WF3_HFT_MAINLINE_20261015.md)。任为方法参考，不为器件/教师参考；EXP-051--053 仅保留辅助实现检查。下一步补齐高频候选参数护照、物理教师验收与正常带载 PWM 接口合同，再移植辨识方法；不继续任模型复现，不把旧模型定位率当作高频验证。

WF3 最新用户纠偏（2026-10-15）：任富强为**方法参考而非器件/模型参考**；研究对象始终是我们自己的高频变压器。停止任氏电力变压器模型和参数案例复现，EXP-051--053 仅保留作辅助实现检查，不作为高频变验证证据，其后续原模型实验建议均暂停执行。下一步先明确高频变物理基准及正常 PWM 观测条件，再移植任式灵敏度、判据、选参和局部修正方法；不照搬工频参数、边界或简化假设。

WF3 任式基线优先（2026-10-15）：[EXP-053](experiments/experiment53_ren_diagnostic_baseline_20261015/REPORT.md)。原 V11 七段带互感参数、正向/Jacobian/MDI/广义逆辅助函数通过 MATLAB/Python 对照。固定已知单段 Ck 家族的自动实例，PWM 同 ODPA 边界无噪 14/14，带噪每块三点主段命中 24/28、支持位置正确 12/28；非作者人工轨迹重放、非带载在线或高频教师认证。用户要求先完善任式现有流程，再按具体困难加码；下一步原式综合判据与人工选参/接受复核，暂缓 OED/新增测点/GNN。

WF3 逐段定位更新（2026-10-15）：[EXP-052](experiments/experiment52_ladder_fault_pwm_discrimination_20261015/REPORT.md)。完整梯形网络 20 个单段 Ck 变化候选、未知幅度；理想已校准背景中，PWM 两路 DM 镜像歧义，唯一定位 0/160；四端电流正确唯一定位 85/160，未观察到错误唯一定位，其余拒绝。数值检查与独立重跑通过，非高频教师/实机认证，不训练 GNN。下一步为等总采样预算的正常 PWM 工作点组合信息设计。

WF3 梯形网络接入（2026-10-15）：[EXP-051](experiments/experiment51_ren_pwm_modal_bridge_20261015/REPORT.md)。已连接任氏 10+10 段原函数、规定 PWM、条件 Fisher、带噪诊断优化和学习初值接口；COMSOL 中点 C/频变 Z 仅检查既有三锚点。对称算例的首尾镜像产生相同两路 DM 响应，三区更新拒绝。用户新主线为完整梯形网络上的少量局部变化辨识，不固定三区；下一步为逐段变化字典的 PWM 可区分性试验，不继续三区/GNN 训练。

WF1 双锚点更新（2026-10-15）：[Liu 三电容目标 + Musznicki 脉冲基线的统一协议](experiments/workflow1_port_online_identification_20260923/DUAL_ANCHOR_PLAN_20261015.md)。[EXP-047 目标映射](experiments/experiment47_wf1_dual_anchor_parameter_mapping_20261015/REPORT.md)已确认旧 `Cx` 不能无条件充当端口 `Cps`。[EXP-048 参考杂散可辨识性](experiments/experiment48_wf1_three_cap_reference_20261015/REPORT.md)进一步确认：理想已校准单工况 DAB 三目标秩为 3；若两端同参考并联杂散也未知，则五列联合秩仅为 3、三目标条件秩仅为 1，`Cp/Cs` 与夹具杂散完全混淆。下一唯一动作是独立校准/去嵌参考杂散，再做同器件四路径比较。两实验均非实物在线证明。

WF1 当前方向已收敛：[成果、潜力与论文主线报告（2026-09-30）](experiments/workflow1_port_online_identification_20260923/WF1_MAINLINE_REPORT_20260930.md)。围绕自然 PWM 单一工况、能量等效电容与背景联合估计推进；历史实验的后续建议由此报告统一取代，不自动追加新实验。

最新 WF1 混淆审计：[EXP-038](experiments/experiment38_ground_ambiguity_20260930/REPORT.md)。在允许内部接地分布变化的低维模型内找到精确端口补偿：Cd1 可变 15.74% 而端口矩阵数值不变；不是完整逐匝实物不可辨识证明。下一项仅检查分路径接地测量能否打破此方向。

最新 WF1 背景验证（2026-09-30）：[EXP-037](experiments/experiment37_background_uncertainty_20260930/REPORT.md)。联合端口 L/R/对地/增益估计，独立种子 L/G/R 偏差范围 1/10/5% 时 Cx/Cd1/Cd2 误差 P95 为 0.284/4.758/3.184%；对地 50% 时失败且存在大量误接收。5760 次配对/重复拟合，不是实物或无先验成功。

最新 WF1 拓扑验证（2026-09-30）：[EXP-036 能量完整电容等效模型](experiments/experiment36_energy_complete_capacitance_topology_20260930/REPORT.md)。保留Cx，改用Cd1/Cd2及三个耦合系数；12器件，1944条件试验，48V噪声/增益联合辨识条件通过。磁和接地背景仍已知，不是实物或无先验完整成功。

最新 WF1 验证（2026-09-30）：[EXP-035 区间先验三类电容联合辨识](experiments/experiment35_interval_pwm_identification_20260930/REPORT.md)。保留全部目标未知量，未见器件、自然 PWM、分布变化与增益干扰；四案例联合验收未通过，不能将单项跨绕组电容精度代表完整任务成功。

## 早期可辨识性阶段（2026-07-06 至 2026-07-17）

完整归档位于 `experiments/legacy_identifiability_20260706_20260717/`，包含：

1. PWM/Fisher 信息矩阵可辨识性扫描；
2. 多端口 `Y11/Y12/Y22` 可观测性比较；
3. Monte Carlo 带噪参数反演；
4. E-optimal OED 频点选择；
5. 弱参数固定后的降维 OED；
6. 模型失配条件下的 Robust OED；
7. Vector Fitting 及噪声加权拟合；
8. 文献 IC/TC 电容提取复现；
9. 时域 PWM/PRBS 在线频响重构；
10. 宽频机理模型与接地条件复现；
11. `Cps` 到跨绕组位移电流的工程闭环；
12. DAB 多窗口两端口 `Ls+Cps` 联合辨识；
13. 独立复杂前向模型失配验证；
14. 开关状态 DAB 先导实验；
15. CUDA 物理锚定 AI 残差学习。

## 独立实验目录

- `experiment8_switch_state_dab_20260715/`：实验八完整结果。
- `experiment9_ai_residual_pilot_20260716/`：实验九数据、模型权重、图表与记录。
- `experiment10_segmented_ladder_identification_20260721/`：分段梯形网络与局部参数可辨识性。
- `experiment11_segmented_hft_simscape_validation_20260728/`：Simscape 与矩阵模型独立实现比较。
- `experiment12_segmentation_strategy_20260817/`：均匀、物理层和信息引导分段比较。
- `experiment13_parametric_four_terminal_hft_20260821/`：参数化四端子完整电感/跨绕组电容 Simscape 模型。
- `experiment14_dab_switching_20260821/`：分布参数高频变压器接入 DAB 开关运行的回归实验。
- `experiment15_hft_graph_physics_20260901/`：匝级图数据契约、可微矩阵/Kron 求解与物理合规基线。
- `experiment16_falcon_hft_gnn_20260909/`：FALCON 风格同质 GNN、HFT 分型关系 GNN 与结构化物理反演闭环。
- `experiment17_fisher_oed_subspace_20260909/`：八参数逐端口/逐频点 Fisher 信息、log-det OED、原参数筛选与低秩可辨识子空间反演。
- `experiment18_local_hetero_gnn_20260910/`：局部耦合扰动、DAB 自然谐波条件下的逐匝同质/分型/edge-centric 异构 GNN 对照；含绝对目标与局部残差目标消融。
- `experiment19_learnable_coupling_selection_20260910/`：在相同跨绕组电容边预算下比较距离、幅值、Fisher 代理、真值 oracle 与可学习门控；由精确矩阵求解器验证端口、内部电压和位移电流率失真。
- `experiment20_comsol_turn_matrix_teacher_20260915/`：COMSOL 逐匝高保真教师模型；先提取 4+4 匝 Maxwell 电容矩阵，再扩展至频变阻抗/电感矩阵，并回灌 EXP-015/019。
- `experiment21_comsol_gnn_minimal_20260916/`：12 个参数化 COMSOL 几何、多窗口端口观测、五维物理合法参数化、CUDA edge-centric GNN 与物理反演最小闭环。
- `experiment22_model_mismatch_robust_inverse_20260916/`：在频变电阻、对地寄生和测量链路失配下比较标称、GNN、纯物理及混合反演；结果显示当前 GNN 尚未超过物理基线。
- `experiment23_edge_selection_measurement_update_20260917/`：GNN同时学习静态重要耦合边和测量条件化的稀疏$C_{ij}/M_{ij}$更新；物理矩阵/Kron求解器负责最终响应验证。
- `experiment24_fisher_identifiable_graph_modes_20260917/`：对56维逐匝$C/M$边更新构造Fisher/SVD模态；结果显示现有两端口观测仅支持约3个强耦合组合方向。
- `experiment25_dab_pwm_time_domain_observability_20260917/`：比较单窗口、重复窗口和多独立 DAB PWM 窗口对完整两端口导纳恢复及内部参数可观测性的影响。
- `experiment26a_task_preserving_graph_sparsification_20260920/`：在4+4至32+32匝矩阵物理模型上，对跨绕组电容边与互感关系进行等预算压缩；新增位移电流任务指标，证明电容图可稀疏排序，而互感矩阵必须采用保持正定性的低秩/模态压缩，不能独立二值删边。
- `experiment27_online_modal_identification_20260920/`：将逐匝图在线更新收缩为跨绕组电容整体尺度和两个正定磁模态；使用 DAB 多窗口、宽频小信号、Spectral Mode Perceiver 与物理校正。结果证明磁模态可恢复，但当前端口观测中的电容 Fisher 信息仍不足，必须进入 Cps 定向 OED。
- `experiment28_physical_mode_fisher_20260921/`：预定义七个物理候选模态并进行条件 Fisher 审计；两端口观测下轴向三个跨绕组电容区域几乎共线。
- `experiment29_auxiliary_observation_rank_20260922/`：比较两端口派生组合、高阻内部抽头和第三端口的可辨识性增益；内部访问显著改善信息条件，但单个附加测点仍未达到实用轴向定位精度。
- `experiment30_fisher_gated_active_graph_20260923/`：在真实噪声、有限带宽、抽头加载和成本约束下枚举双通道组合，并在未见几何上执行带噪非线性反演；`P2+P4` 虽显著提高信息，但实用秩仍为零，Fisher 门控成功阻止无支撑的轴向 `C_WW` 更新。
- `experiment31_task_participation_modes_20260923/`：用内部电压、节点净位移电流和电场能敏感性构造任务参与电容模态，并与几何分区模态公平比较；未见几何 Fisher 条件改善约 3.29 倍，但实用秩仍为零，不能启动 GNN 反演。
- `experiment32_single_window_edge_identification_20260923/`：绕过完整两端口导纳重构，直接用单个自然 SPS-DAB 工况的宽频边沿估计整体跨绕组电容尺度与两个磁模态；单工况已足够恢复磁模态且与四工况直接法近似等价，但电容尺度仍未达到预注册精度。

## 最新成果入口

- EXP-034：`experiments/experiment34_comsol_edge_physical_identification_20260928/REPORT.md`。12个COMSOL矩阵的四端子网络、周期FFT/原副边事件/标准Morlet CWT，720次主估计+60次单边沿消融。明确的跨绕组支路总和误差P95约1.21%（双事件）、2.34%（单原边事件），但内部两组电容未通过，22次错误门控接受；不等于Liu Pi三电容或实物任务完成。

- EXP-033：`experiments/experiment33_port_charge_online_20260928/REPORT.md`。固定 DAB 工况、双侧绕组净电流、边沿电荷回归；2,100 组仿真。直接电容组合及人为固定比例下的条件总量通过常规场景；补充 `COMSOL_PRIOR_AUDIT.md` 使用现有 12 个 COMSOL 电容矩阵，显示该比例跨几何失效。不能宣称目标实体电容或实物在线辨识完成。

- EXP-016 PDF：`experiments/experiment16_falcon_hft_gnn_20260909/output/pdf/EXP016_FALCON_HFT_GNN_实验报告.pdf`
- EXP-017 PDF：`experiments/experiment17_fisher_oed_subspace_20260909/output/pdf/`
- EXP-018 PDF：`experiments/experiment18_local_hetero_gnn_20260910/output/pdf/EXP018_report.pdf`
- EXP-019 报告：`experiments/experiment19_learnable_coupling_selection_20260910/实验十九阶段报告.md`
- EXP-019 关键结果：`experiments/experiment19_learnable_coupling_selection_20260910/results/`
- EXP-021 报告：`experiments/experiment21_comsol_gnn_minimal_20260916/实验二十一阶段报告.md`
- EXP-021 关键结果：`experiments/experiment21_comsol_gnn_minimal_20260916/results/`
- EXP-022 报告：`experiments/experiment22_model_mismatch_robust_inverse_20260916/实验二十二阶段报告.md`
- EXP-023 报告：`experiments/experiment23_edge_selection_measurement_update_20260917/实验二十三阶段报告.md`
- EXP-023 关键结果：`experiments/experiment23_edge_selection_measurement_update_20260917/results/`
- EXP-024 报告：`experiments/experiment24_fisher_identifiable_graph_modes_20260917/实验二十四阶段报告.md`
- EXP-024 关键结果：`experiments/experiment24_fisher_identifiable_graph_modes_20260917/results/`
- EXP-025 报告：`experiments/experiment25_dab_pwm_time_domain_observability_20260917/实验二十五阶段报告.md`
- EXP-025 关键结果：`experiments/experiment25_dab_pwm_time_domain_observability_20260917/results/`
- EXP-026A 报告：`experiments/experiment26a_task_preserving_graph_sparsification_20260920/实验二十六A阶段报告.md`
- EXP-026A 关键结果：`experiments/experiment26a_task_preserving_graph_sparsification_20260920/results/`
- EXP-027 报告：`experiments/experiment27_online_modal_identification_20260920/实验二十七阶段报告.md`
- EXP-027 诊断激励结果：`experiments/experiment27_online_modal_identification_20260920/results_pilot_20V/`
- EXP-028 报告与结果：`experiments/experiment28_physical_mode_fisher_20260921/`
- EXP-029 报告与结果：`experiments/experiment29_auxiliary_observation_rank_20260922/`
- EXP-030 报告与结果：`experiments/experiment30_fisher_gated_active_graph_20260923/`
- EXP-031 报告与结果：`experiments/experiment31_task_participation_modes_20260923/`
- EXP-032 报告与结果：`experiments/experiment32_single_window_edge_identification_20260923/`
- EXP-020--022 综合 PDF：`reports/exp21_22_detailed_20260916/output/pdf/EXP020_022_COMSOL_GNN_detailed_report.pdf`
- PDF 总合集：`reports/experiment_report_pdf_collection_20260908/`
- 任富强博士论文：`literature/source_papers/任富强4117004009博士学位论文.pdf`

## 阅读顺序

- EXP-045（2026-10-13）：`experiments/experiment45_comsol_teacher_validation_20261013/REPORT.md`；开源检索为同目录 `OPEN_SOURCE_MODELS.md`。WF3 教师数值/物理假设审计、外域与密网格检查、六个局部物理扰动和基准独立频域锚点。旧模型外域、C 分辨率及端点电位盖章不支持宽泛物理声明；新结果须按最终 dense manifest 完整验收。基准 0.1/1/10 MHz 中点 C + 场提取 Z 的最大四路模态电流误差约 0.187%，不是 80 MHz、实机或所有扰动频域已通过。优先于 EXP-039/040 的下一动作建议；暂不继续旧教师上的 GNN 训练。

- EXP-040（2026-10-10）：`experiments/experiment40_ideal_pwm_gnn_gain_20261010/REPORT.md`。按用户要求固定理想模型评价 GNN；4096 训练、256 验证、48 测试观测，零错时/20、30 ns 错时配对。零错时纯物理目标 RMSE 0.012274、内部位移电流误差 4.388%，已有恢复证据。GNN 长预算初值与纯物理近乎等价、没有稳定加速；GNN 学习正则没有稳定超过简单先验或 MLP，跨几何收益不一致。下一项仍是零错时理想模型下的内部任务监督对照，暂缓真实条件压力测试。

- EXP-039（2026-10-09）：`experiments/experiment39_wf1_wf3_pwm_bridge_20261009/REPORT.md`。复用 WF1 四端口规定 PWM 平台接入 WF3 三维内部任务基；接口、差分与 Parseval 检查通过。两评估几何中，零错时任务基纯测量最坏局部方向标准差 0.04613；规定错时、增益先验下 16 例目标坐标 RMSE 从 0.05638 降至 0.003548，下降沿白化 RMS 1.0178。仅同模型仿真先导，未纳入最新背景模型、相关噪声及内部任务验收；15/16 例仍达到 60 次优化预算，不宣称完全收敛或实物在线完成。

建议先阅读早期归档中的实验一至九总报告，再依次阅读实验十至十九报告。
Fisher/OED 工作不是被后续实验替代；EXP-017 已进一步证明，形式满秩不等于数值稳定，三端口互补、频点 OED 和参数子空间降维应先于继续增加网络复杂度。
EXP-018 回到逐匝 GNN 主线，结论是异构关系在局部残差的端口和内部电压任务上仅有小幅优势，跨绕组边电流和局部定位仍未解决。
EXP-019 首次把 AI 输出改成耦合边选择。可学习门控接近位移电流 oracle，但也证明当前合成 Cps 矩阵在 40% 边预算下仍有约 28% 位移电流误差；只看端口误差会错误地认为裁剪已经足够。
