## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: audit + run
- Origin Date: 2026-11-06
- Verification Status: UNVERIFIED（运行前）
- Version Label: lab56_plan_v1

# LAB56：独立物理工况扩充流程验证

## 目的

在扩大到 60 个域内和 20 个 OOD 物理配置之前，先用 12 个全新配置验证 MATLAB 数据生成、事件检测、严格总预算、质量分配和物理估计全链路。本实验不重复 LAB51–55 的噪声扩增实验。

## 预注册设计

- 8 个域内配置：对 `Cp/Cs/Cps`、漏感、参考电流幅值和相位做确定性 Latin Hypercube 设计。
- 4 个 OOD 配置：至少一个电容和相位超出域内范围，同时保持正值与有限范围。
- 开关频率固定为模型真实使用的 70 kHz；5 ns 本地求解器，仿真至 80 us，导出 50–80 us。
- 每个配置使用独立 MATLAB 进程，避免同一会话第二次仿真的工作区状态污染。
- 源模型只在内存中改参，不保存。

## 成功判据

1. 12/12 个配置完成，每例 6001×6，无 NaN/Inf。
2. 至少检测到 5 个具有完整 `[-350,+450] ns` 窗口的自然换流事件。
3. 新参数确实改变端口波形，配置间不能是重复输出。
4. 正式总预算按唯一绝对采样时刻计数；任何重叠位置只能计一次。
5. 流程通过后才扩大到 60+20；若失败，保留异常并停止扩容。

## 正式命令

```powershell
& 'D:\高频变压器\.venv-gnn\Scripts\python.exe' scripts\generate_design.py
1..12 | ForEach-Object { & 'F:\Matlab\bin\matlab.exe' -batch "addpath('D:\高频变压器\hft-worktrees\experiments\experiments\workflow1_port_online_identification_20260923\LAB56_A_INDEPENDENT_CONFIG_PILOT_20261106'); run_pilot_config($_)"; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } }
& 'D:\高频变压器\.venv-gnn\Scripts\python.exe' scripts\analyze_pilot.py
```
