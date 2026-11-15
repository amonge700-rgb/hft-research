# 原工作区近期实验的公开归档

这些目录原来位于Git工作区之外。本次将代码、研究报告、轻量矩阵、CSV/JSON和报告图表复制到仓库，不修改原目录。它们与经典EXP编号不同，也不能仅按编号判断属于同一研究支线。

## 六系数四端口电流建模

- [LAB60：Liu式开短路磁性补丁检查](LAB60_LIU_OCSC_MAGNETIC_PATCH_20261110/REPORT.md)
- [LAB61：近似IW+OW教师与DAB](LAB61_APPROX_PROTOTYPE_DAB_20261112/)
- [LAB62B：新教师上的RLC拟合](LAB62B_RLC_ON_LAB61_20261112/REPORT.md)
- [LAB63B：分层误差归因](LAB63B_LAYERED_RLC_ATTRIBUTION_20261112/REPORT.md)
- [LAB64B：六坐标提升的非唯一性](LAB64B_SIX_COORDINATE_LIFT_TEST_20261112/REPORT.md)
- [LAB65B：两个对地量与六系数拟合](LAB65B_UNIFORM_GROUND_SIX_PORT_20261112/REPORT.md)
- [LAB66B：教师对地形状诊断](LAB66B_GROUND_SHAPE_UPPER_BOUND_20261112/REPORT.md)
- [LAB67B：冻结跨工况预测](LAB67B_FROZEN_CROSS_CONDITION_20261112/REPORT.md)
- [LAB68B：稳态及逐周期诊断](LAB68B_STEADY_GATE_20261112/REPORT.md)
- [LAB69B：虚拟离线锚定及电流总和误差下界](LAB69B_VIRTUAL_OFFLINE_ANCHOR_20261113/REPORT.md)
- [收敛方案及最新执行结果](notes/WF_B_FINAL_CONVERGENCE_PLAN_20261113.md)（文件名保留历史身份）

主IW基准仍在[LAB51](../workflow1_port_online_identification_20260923/LAB51_TOTAL_PORT_CURRENT_20261105/REPORT.md)，未以新数据覆盖。

## 经典三电容方向

- [LAB67：实物前的三电容材料](LAB67_FINAL_3C_PREHARDWARE_20261112/)
- [该路线的同日状态说明](../../docs/NORMAL_DAB_3C_STATUS_20261115.md)

## 复算说明

目录中的代码保留原研究路径约定。原工作区以D盘项目根目录为公共入口，部分程序直接引用该目录和另一个实验目录。公开归档调整的是存放位置，不是研究算法；在其他机器复算前需配置原始数据和路径。大模型、MAT日志和Simulink二进制未打包，未发表稿件也不在此归档中。结果中的磁性背景、对地先验、频带、离散化及失败判据应与各原报告一并阅读。
