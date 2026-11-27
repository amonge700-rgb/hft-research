# 正常 DAB 三电容辨识

## 目标

在不注入扫频或诊断脉冲的条件下，仅利用正常 DAB PWM 的端口电压、电流，辨识经典端口等效电容 `Cp`、`Cs`、`Cps`。

## 方法与验证

多事件时域使用原始运行记录联合估计三电容。单事件频域由另一训练窗的原始端口频谱直接回归，保留有限窗边界项。两路共享电路定义与磁参数，并各自冻结参数预测共同留出的电流。周期傅里叶用于分析 PWM 谐波信息。

[当前状态与试验计划](../../docs/NORMAL_DAB_3C_STATUS_20261128.md) · [LAB77–80 结果](../../experiments/normal_dab_time_frequency_validation_20261123/README.md)

## 关键证据链

- [经典三电容自然事件基线](../../experiments/workflow1_port_online_identification_20260923/LAB41_CLASSIC_3C_NATURAL_EVENT_20261027/REPORT.md)
- [时间分辨率与收敛性](../../experiments/workflow1_port_online_identification_20260923/LAB49_CLASSIC_3C_TIME_RESOLUTION_20261104/REPORT.md)
- [Matlab 锚点与选择器系列](../../experiments/workflow1_port_online_identification_20260923/LAB52_A_MATLAB_ANCHORS_20261105/REPORT.md)
- [独立配置与漏感修正](../../experiments/workflow1_port_online_identification_20260923/LAB56_A_INDEPENDENT_CONFIG_PILOT_20261106/REPORT.md)
- [测量链时延剖面](../../experiments/workflow1_port_online_identification_20260923/LAB58_A_DELAY_PROFILE_CALIBRATION_20261106/REPORT.md)
- [单边沿傅里叶消融](../../experiments/workflow1_port_online_identification_20260923/LAB59_A_SINGLE_EDGE_FOURIER_20261108/REPORT.md)
- [IW+OW 电容矩阵更正](../../experiments/workflow1_port_online_identification_20260923/LAB60_IW_OW_CAP_CORRECTION_20261110/REPORT.md)
- [LAB67 低阶模型内验证](../../experiments/latest_workspace_runs_20261115/LAB67_FINAL_3C_PREHARDWARE_20261112/REPORT.md)

