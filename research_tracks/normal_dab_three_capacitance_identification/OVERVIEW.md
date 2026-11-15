# 正常 DAB 三电容辨识

## 目标

在不注入扫频或诊断脉冲的条件下，仅利用正常 DAB PWM 的端口电压、电流，辨识经典端口等效电容 `Cp`、`Cs`、`Cps`。

## 三条方法路线

1. 周期波傅里叶分解：判断正常 PWM 离散谐波中包含多少参数信息，不把离散谱冒充连续扫频。
2. 单陡边沿傅里叶分解：解释原边/副边自然换流沿分别暴露哪些电容方向；用于可见性分析，不作为最终单独估计器。
3. 多事件时域辨识：五个自然事件、共享三电容、每个事件独立磁初态；这是当前冻结的参数输出方法。

## 关键证据链

- [经典三电容自然事件基线](../../experiments/workflow1_port_online_identification_20260923/LAB41_CLASSIC_3C_NATURAL_EVENT_20261027/REPORT.md)
- [时间分辨率与收敛性](../../experiments/workflow1_port_online_identification_20260923/LAB49_CLASSIC_3C_TIME_RESOLUTION_20261104/REPORT.md)
- [Matlab 锚点与选择器系列](../../experiments/workflow1_port_online_identification_20260923/LAB52_A_MATLAB_ANCHORS_20261105/REPORT.md)
- [独立配置与漏感修正](../../experiments/workflow1_port_online_identification_20260923/LAB56_A_INDEPENDENT_CONFIG_PILOT_20261106/REPORT.md)
- [测量链时延剖面](../../experiments/workflow1_port_online_identification_20260923/LAB58_A_DELAY_PROFILE_CALIBRATION_20261106/REPORT.md)
- [单边沿傅里叶消融](../../experiments/workflow1_port_online_identification_20260923/LAB59_A_SINGLE_EDGE_FOURIER_20261108/REPORT.md)
- [IW+OW 电容矩阵更正](../../experiments/workflow1_port_online_identification_20260923/LAB60_IW_OW_CAP_CORRECTION_20261110/REPORT.md)
- [最终实物前冻结试验](../../experiments/latest_workspace_runs_20261115/LAB67_FINAL_3C_PREHARDWARE_20261112/REPORT.md)

## 当前结论

三电容方向已达到“只差实物验证”的程度。最终 320 个仿真评分案例均保持秩 3；同步链 P95 最大参数误差 0.01085%，独立校准链 P95 为 2.0042%。这些是实物前数值结果，不能写成硬件辨识成功。

冻结方法、COMSOL 更正和剩余硬件门槛见 [当前状态](../../docs/NORMAL_DAB_3C_STATUS_20261115.md)。
