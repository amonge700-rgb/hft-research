# 六系数四端口电流建模

## 目标与名称

本主题研究四端口三维模态空间中的对称能量矩阵六系数，以及其等价的六条带符号端子支路表示。它不等同于“已经测得六只普通物理电容”，因此仓库统一称为“六系数四端口电流建模”；只有报告明确采用非负支路时才称“六电容支路模型”。

## 关键证据链

- [六个非负端子电容支路对照](../../experiments/workflow1_port_online_identification_20260923/LAB45_NONNEGATIVE_SIX_BRANCH_20261030/REPORT.md)
- [CM/DM 耦合机制](../../experiments/workflow1_port_online_identification_20260923/LAB46_CM_DM_COUPLING_20261030/REPORT.md)
- [正常 SPS/TPS 与死区信息](../../experiments/workflow1_port_online_identification_20260923/LAB48_TPS_MATCHED_DEADTIME_20261101/REPORT.md)
- [四端总电流冻结预测](../../experiments/workflow1_port_online_identification_20260923/LAB51_TOTAL_PORT_CURRENT_20261105/REPORT.md)
- [背景灵敏度与鲁棒拟合系列](../../experiments/workflow1_port_online_identification_20260923/LAB52_BACKGROUND_SENSITIVITY_20261105/REPORT.md)
- [近期 LAB60–LAB69B 归档](../../experiments/latest_workspace_runs_20261115/README.md)
- [虚拟离线锚定压力测试](../../experiments/latest_workspace_runs_20261115/LAB69B_VIRTUAL_OFFLINE_ANCHOR_20261113/REPORT.md)

## 当前结论

- 在原 IW 教师固定背景下，六系数相对三系数对 H2/H3 的 1.1–2.0 MHz 四端电流预测有明显增益：误差由 10.91%/10.08% 降至 1.56%/2.24%。
- 该结果依赖教师磁性和对地背景，不证明六个真实物理电容已恢复，也不支持 2.1–4.0 MHz 外推。
- 在新的 IW+OW 教师和虚拟独立锚定背景下，高次谐波误差仍约 31.7%–33.5%；四端电流总和不匹配给出超过 24% 的误差下界。该负结果已封存，不再靠增加拟合自由度掩盖。

因此，本主题可作为“有限频带、受背景条件约束的六系数端口预测”继续推进；离物理参数辨识完成仍缺同一样机的低压独立锚定、四端同步实测和冻结跨工况验证。
