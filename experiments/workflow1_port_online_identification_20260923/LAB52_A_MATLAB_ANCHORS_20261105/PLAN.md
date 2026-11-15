# LAB52：路线 A 的 MATLAB 闭环参数—工况锚点

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: plan + run
- Origin Date: 2026-11-05
- Verification Status: UNVERIFIED（运行前）
- Version Label: lab52_plan_v1

## 目的

为路线 A 提供不由 Python 端口方程直接生成的闭环锚点，检查后续选择器在真实 Simscape 开关闭环中是否保持排序。该小数据集只作外部锚点，不承担神经网络训练。

## 配置

- 模型：`D:/高频变压器/wf1_classic_3c_closedloop_20261022/model` 的独立 R2021a 三电容闭环副本。
- 三组电容：标称、`[0.85,1.15,0.90]×`、`[1.15,0.85,1.10]×`。
- 四个正常控制状态：8 A/0 相位、4 A/0 相位、2 A/π/2 相位、4 A/π/2 相位；控制器偏置固定为 0 A。
- 共 12 个独立仿真配置；100 kHz、5 ns 本地后向欧拉、80 us。
- 每个配置只导出 50–80 us 的 `t,vp,vs,vps,ip,is`。
- 模型只在 MATLAB 内存中改参数，不保存 `.slx`。

## 成功判据

- 12/12 仿真完成；每个 CSV 为 6001×6，时间步长 5 ns、无 NaN/Inf。
- 三电容和控制状态写入机器清单。
- 源 `.slx` 的文件大小和修改时间运行前后不变。

## 正式命令

```powershell
1..12 | ForEach-Object { & 'F:\Matlab\bin\matlab.exe' -batch "addpath('D:\高频变压器\hft-worktrees\experiments\experiments\workflow1_port_online_identification_20260923\LAB52_A_MATLAB_ANCHORS_20261105'); run_one_anchor($_)" }
```

## 预注册修订（首次批跑后）

首次批跑中 `cfg_01` 成功，但在同一已编译模型会话内把控制器 `Bias` 从 0 A 改为 2 A 时，内部前馈块报参数索引冲突。偏置固定为 0 A 后，第二次批跑仍在 `cfg_02` 的增量仿真阶段复现，证明根因是该模型完成一次仿真后的工作区状态，而非偏置数值。正式运行改为每个配置一个全新 MATLAB 进程，并只扫描参考幅值和相位。失败尝试单独记录于 `RUN_ATTEMPT.md`，不计入最终 12 个锚点。

