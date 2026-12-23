# HFT Research

**DAB 实验电脑入口** · [V2.1 控制板部署与工况表](experiments/dab_pwm_ccs_v2/README.md) · [A/B 测量清单](experiments/dab_pwm_ccs_v2/MEASUREMENT.md) · [下载独立源码 ZIP](https://github.com/amonge700-rgb/hft-research/raw/refs/heads/main/experiments/DAB_PWM_V2_1_AB.zip)

F28377D CPU1_RAM，仅隔离逻辑验证。默认关闭 GPIO14 同步，保留编译阻断；不是带功率固件。

高频变压器宽频建模、分段梯形网络、在线参数辨识与物理引导 AI 实验仓库。

## 最近研究更新 2026-12-18

- [DAB 实测｜六支路的高带改善来自哪里？](experiments/dab_bench_coupling_20261218/README.md) 整理两批实测、三档差异、同夹核查及 140/160 V 回顾性互验。附谐波残差分解、奇次训练对照及轻量复算数据；未验证六个物理电容真值。

## 最近研究更新 2026-12-08

- [测量门槛与目标导向选频](experiments/dab_pwm_frequency_comparison_20261203/REPORT.md)：补全 0.1–2 MHz 的低／高带单线与净共模谱线统计，以及 20 kHz 同预算的选频对照。固定背景的仿真显示，先筛可测性、再按预测目标选线有条件地优于按电流大小选线。
- [LAB85B：20 kHz 低环流候选](experiments/dab_pwm_frequency_comparison_20261203/LAB85B_DAB_20KHZ_LOW_CIRCULATION_20261203/REPORT.md)：保存给定电压回放、同输入校核和闭环未完成记录；不把回放当成闭环或实测。

## 最近研究更新 2026-12-03

- [DAB 20／50／100 kHz 与 SPS／TPS 实验汇总](experiments/dab_pwm_frequency_comparison_20261203/REPORT.md)汇总三档 SPS 的三电容瞬态、六系数周期预测和 100 kHz 的 TPS 对照。平台设计方已确认 20–100 kHz 可调，各档带载工况和 TPS 硬件支持待验证。

## 最近研究更新 2026-11-28

- [正常 DAB 三电容时频辨识与实机计划](docs/NORMAL_DAB_3C_STATUS_20261128.md)汇总多事件时域主方法、单事件频域对照及共同的留出电流预测。
- [LAB77–80 实验与轻量结果](experiments/normal_dab_time_frequency_validation_20261123/README.md)记录接线定义更正、低频共模验证和正常 DAB 交叉试验。
- 六系数方向保留 IW 有限频带冻结预测结果，以及 IW+OW 下对背景和分布动态的敏感性。

## 上次批量公开同步：2026-11-15

本次同步代码、研究报告、轻量数值结果和报告图表；按作者选择，**未发表论文的LaTeX/PDF、冻结稿及修订稿不公开上传**。大型COMSOL模型、原始MAT日志、仿真模型二进制、依赖环境及第三方论文原文保留本地，公开清单见[同步范围与说明](docs/PUBLIC_SYNC_20261115.md)。本次上传没有重新运行研究实验，也不代表完成实物验证。

- [正常DAB三电容路线历史状态](docs/NORMAL_DAB_3C_STATUS_20261115.md)：与六系数方向分开阅读。
- [六系数IW端口电流预测](experiments/workflow1_port_online_identification_20260923/LAB51_TOTAL_PORT_CURRENT_20261105/REPORT.md)：同背景下H2/H3高次四端误差由三系数的10.91%/10.08%降至1.56%/2.24%；是教师背景条件下的数值结果。
- [正常SPS/TPS信息与冻结预测](experiments/workflow1_port_online_identification_20260923/LAB48_TPS_MATCHED_DEADTIME_20261101/REPORT.md)：单个TPS点最弱信息方向增强，两者均为秩6，不能推广为TPS必然提升秩。
- [近期工作区实验归档](experiments/latest_workspace_runs_20261115/README.md)：收录原工作区根目录的LAB60–LAB69等代码、报告和轻量数据，保留原实验身份。
- [LAB69B虚拟离线标定与冻结测试](experiments/latest_workspace_runs_20261115/LAB69B_VIRTUAL_OFFLINE_ANCHOR_20261113/REPORT.md)：锚点准确而高次预测仍失败的结果一并公开，不将虚拟标定写成实物成功。
- [文件清单及SHA256](shared_data_manifest/sync_20261115/included_files.csv)：不含论文草稿内容；[本地保留的模型与数据清单](shared_data_manifest/sync_20261115/local_only_files.csv)。

## 按研究主题组织

仓库不再使用 `WF1/WF2/WF3` 作为当前分类。历史实验目录和文件名保持不动，以保留复现路径；新导航按研究对象命名：

- [正常 DAB 三电容辨识](research_tracks/normal_dab_three_capacitance_identification/OVERVIEW.md)：多事件时域辨识与单事件直接频域对照，正在准备实机先导采集。
- [六系数四端口电流建模](research_tracks/six_coordinate_port_current_modeling/OVERVIEW.md)：区分六系数能量等效、非负六电容支路与真实物理电容，保留 IW 有效结果和 IW+OW 失败压力测试。
- [逐匝电磁正向建模](research_tracks/turn_level_electromagnetic_forward_modeling/OVERVIEW.md)：COMSOL、逐匝矩阵、Kron、Simscape 与 DAB 回放。
- [内部状态反演与学习](research_tracks/internal_state_inverse_modeling/OVERVIEW.md)：低维模态、局部变化、GNN 与预训练迁移，作为独立后续方向。

总入口见[研究主题导航](research_tracks/README.md)。

## 实验导航

- [当前主题总入口（新对话从这里接管）](research_tracks/README.md)
- [完整实验索引](EXPERIMENT_INDEX.md)
- [全仓库实验报告审计](docs/EXPERIMENT_REPORT_AUDIT_20261115.md)
- [历史轻度总控](docs/LIGHTWEIGHT_CONTROL.md)
- [历史 EXP-018 阶段计划](docs/NEXT_EXPERIMENT_PLAN.md)
- [PDF 报告合集与阅读顺序](reports/experiment_report_pdf_collection_20260908/README_报告索引.md)
- [参考文献与来源说明](literature/README.md)

### 历史核心实验（EXP-013 至 EXP-029）

- `experiment13_parametric_four_terminal_hft_20260821`：参数化四端子 Simscape 模型；
- `experiment14_dab_switching_20260821`：分布参数变压器接入 DAB 开关运行；
- `experiment15_hft_graph_physics_20260901`：统一图契约与可微矩阵/Kron 求解器；
- `experiment16_falcon_hft_gnn_20260909`：FALCON 风格 GNN 与 HFT 分型 GNN 基线；
- `experiment17_fisher_oed_subspace_20260909`：Fisher/OED、参数筛选与低秩可辨识子空间。
- `experiment18_local_hetero_gnn_20260910`：匝级正向异构 GNN 与 residual 消融；
- `experiment19_learnable_coupling_selection_20260910`：物理解码的跨绕组电容边选择与率失真分析。
- `experiment20_comsol_turn_matrix_teacher_20260915`：COMSOL 逐匝 Maxwell 电容矩阵与阻抗矩阵教师数据。
- `experiment21_comsol_gnn_minimal_20260916`：12 个参数化 COMSOL 匝级教师、DAB 风格多窗口观测、CUDA GNN 与低维物理反演闭环。
- `experiment22_model_mismatch_robust_inverse_20260916`：复杂前向/简化反演模型失配实验；证明未观测的测量链路与寄生变量会和内部参数混淆，当前 GNN 未超过纯物理反演。
- `experiment23_edge_selection_measurement_update_20260917`：区分离线结构重要性学习与在线参数变化估计；后者受两端口低秩观测限制。
- `experiment24_fisher_identifiable_graph_modes_20260917`：用 Fisher/SVD 证明逐边反演失败主要来自观测信息不足。
- `experiment25_dab_pwm_time_domain_observability_20260917`：多 DAB 窗口改善端口矩阵恢复，但不自动解除内部参数混淆。
- `experiment26a_task_preserving_graph_sparsification_20260920`：任务保持的电容稀疏化与正定低秩磁模态压缩。
- `experiment27_online_modal_identification_20260920`：低维在线模态更新及参数补偿审计。
- `experiment28_physical_mode_fisher_20260921`：七个物理候选模态的 Fisher 审计与 3--5 维子集选择。
- `experiment29_auxiliary_observation_rank_20260922`：附加内部观测的条件 Fisher 增益审计；单个理想测点改善显著但仍未达到实用轴向定位精度。

以上保留2026-09-22的阶段记录：当时两端口观测下，轴向三个跨绕组电容区域几乎共线；单个P3高阻抽头或第三端口虽改善信息，但仍不足以证明实用定位。后续EXP-030至EXP-060及WF1各支线的推进，以本页顶部的新入口和实验原报告为准，不把历史“下一步”当当前执行指令。

## 仓库目录

| 目录 | 内容 |
|---|---|
| `experiments/` | 各编号实验的代码、配置、关键结果、图表和报告源文件 |
| `research_tracks/` | 按研究对象命名的主题导航与当前阶段判断 |
| `reports/` | 适合直接阅读的 PDF 汇总与校验清单 |
| `literature/` | 文献索引、阅读说明及经明确授权纳入仓库的原文 |
| `docs/` | 跨实验路线、下一步计划和项目级说明 |
| `shared_data_manifest/` | 仓库外大型数据的清单和可追溯说明 |

## 重要边界

当前分段模型的参数主要来自文献尺度与合成设定。Simscape 验证证明两种实现的一致性，
不等同于证明模型已经准确对应某台实物高频变压器。物理参数仍需通过文献样机、有限元
或实测进行标定。

EXP-021 已建立首批 12 个参数化 COMSOL 匝级矩阵教师，但规模仍不足以支持跨结构泛化结论；当前仍未在实物 DAB 上验证在线辨识精度。

## 仓库规则

- 每项实验使用独立目录和编号；
- 保存代码、配置、随机种子、关键结果、图表和报告源文件；
- 大型原始数据、软件缓存和本地编译产物不进入 Git；
- 每个实验必须说明研究目的、假设、参数来源、验收指标、结果与局限；
- 稳定实验节点提交并推送到 GitHub，不对每个临时运行结果自动提交。

