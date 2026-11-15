# 研究主题导航

本目录按研究对象命名，不再使用 `WF1/WF2/WF3`。实验仍保留原来的 `EXP/LAB` 编号和历史路径，以免破坏脚本、结果清单与既有引用；一个实验可以同时支撑多个主题。

| 研究主题 | 当前目标 | 当前状态 | 入口 |
|---|---|---|---|
| 正常 DAB 三电容辨识 | 从正常 PWM 恢复经典 `Cp/Cs/Cps` | 仿真/实物前闭环完成，只差硬件盲测 | [主题说明](normal_dab_three_capacitance_identification/OVERVIEW.md) |
| 六系数四端口电流建模 | 用六坐标能量等效模型预测四端电流 | IW 教师上有限频带有效；IW+OW 独立锚定压力测试失败，尚非六个物理电容实测 | [主题说明](six_coordinate_port_current_modeling/OVERVIEW.md) |
| 逐匝电磁正向建模 | 建立 COMSOL/矩阵/Simscape 一致的逐匝教师 | 数值链路已建立，56 匝电容与 R/L 已更正；仍缺样机频变校准 | [主题说明](turn_level_electromagnetic_forward_modeling/OVERVIEW.md) |
| 内部状态反演与学习 | 从有限端口观测恢复内部模态、局部状态或任务量 | 已完成多轮可辨识性与 GNN 对照，仍受镜像歧义、域差和实物真值限制 | [主题说明](internal_state_inverse_modeling/OVERVIEW.md) |

跨主题的测量链校准、夹具去嵌、报告审计和数据清单放在 `docs/` 与 `shared_data_manifest/`，不再额外造一个编号工作流。

## 命名规则

- 新研究方向：使用可读的主题名，例如 `normal_dab_three_capacitance_identification`。
- 新实验：继续使用唯一的 `EXP-xxx` 或 `LABxx` 身份，目录名同时写明方法和日期。
- 历史目录中的 `wf1/wf3/WORKFLOW_B` 只表示当时的实验身份，不作为现在的仓库分类。
- 主题页只做导航与阶段判断；原始数值、边界和失败结论以对应实验报告为准。

完整报告覆盖检查见 [实验报告审计](../docs/EXPERIMENT_REPORT_AUDIT_20261115.md)。
