# LAB47 执行记录（2026-11-01）

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run feasibility check
- Verification Status: FIRST_ATTEMPT_BLOCKED; LATER_PROBE_COMPLETED

用户同意按 [预定方案](PLAN.md)试做 TPS。已核查现有四端 56 匝 Simulink 模型存在：`LAB38_FOUR_CURRENT_DAB_20261026/DAB_PowerCircuit.slx` 的 SHA256 为 `4F65D21F1E1748287B288662214FC6168069B46A567EFEB806DEAACFB2F661C6`；顶层 `DualActiveBridgePlant_CurrentCnt.slx` 为 `A47360C05F0FF634FEF4F67330512CDC20BCC03284B355E85D9885FE17DBC477`。没有复制或修改它们。

首次执行环境检查只搜索了 C:、D:，错误地认定 MATLAB 不可用。用户指出 F: 后已核实 `F:\Matlab\bin\matlab.exe`，版本 R2021b，能启动。此前“未生成 TPS 数据”仅是首次检查的历史状态，已被后续试运行替代。

在 LAB47 独立副本中实现了一个探索性 TPS 点，桥内第二腿各增加 1 μs 时移，沿用 H3 的约 2 A 参考和闭环桥间相移。`run_tps_probe.log` 因漏复制 `DAB_DesignSheet.mlx` 在积分前失败；`run_tps_probe_retry.log` 因漏复制 `+wf1iw` 元件在积分前失败；`run_tps_probe_retry2.log` 已完成积分，但导出时误把 Simscape `time(series)` 方法当作字段；修正后 `run_tps_probe_retry3.log` 成功导出 16,001 行波形。三次失败不算独立有效仿真样本，也没有改变预设桥内时移。

完整数值及关口结论见 [REPORT.md](REPORT.md)。这仍不是已通过的公平 SPS/TPS 主实验：TPS 传功约比 SPS 低 20%，门极无显式死区；因而没有开展冻结参数预测。
