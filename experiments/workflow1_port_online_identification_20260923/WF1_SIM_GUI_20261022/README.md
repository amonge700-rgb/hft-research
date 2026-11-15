# WF1 本地联合仿真界面（2026-10-22）

这是一台研究电脑上的桌面前端，直接调用已归档的 [LAB33 MATLAB/Simscape 闭环模型](../LAB33_CLOSEDLOOP_4T_20261020/REPORT.md)，不是网页里的虚拟动画。原始模型和矩阵不改；每次点击“开始新仿真”，程序先检查矩阵，再将所需文件复制到 `runs/时间戳_随机号/`，启动一个新的 MATLAB 批处理进程，把实际输出记录为 `matlab.log`。仿真完成后调用归档的 `export_closedloop_ports.m`，检查成功标记与 CSV，再画图。退出码异常但 CSV 与标记有效时会显式提示，不能悄悄算正常。

## 启动

在 PowerShell 运行：

```powershell
& 'D:\HFT_AI\envs\hft-ident\python.exe' 'D:\高频变压器\hft-worktrees\experiments\experiments\workflow1_port_online_identification_20260923\WF1_SIM_GUI_20261022\app.py'
```

首先可点“先看已归档 80 µs 波形（不重跑）”学习界面；它只读取 LAB33 已保存的 CSV。新仿真需要 `F:\Matlab\bin\matlab.exe`、可用的 Simulink/Simscape 许可证和该机现有模型依赖。菜单“输入与启动”可选择三份 CSV：56×56 电感 `L`（H）、56×56 电阻 `R`（Ω）、58×58 节点电容 `C`（F）；默认是实验室 **IW-only** COMSOL 导出。可选择 10–80 µs 整数周期时长，以及已经做过比较的 1 ns 或 5 ns 本地后向欧拉步长。100 kHz 开关、桥控制、外串电感和器件设置固定在 LAB33 模型中，界面不会擅自改动。`.mph` 不是直接输入；它需要独立源扫、单位、节点次序与被动性核查，不能仅“上传”便接入 DAB。

“仿真过程”显示 MATLAB 原样输出和已经过去的墙上时间。求解器可能长时间不打印迭代进度，故界面只显示忙碌状态，不声称知道百分比。运行目录里的 `manifest.json` 保存输入来源、SHA-256、被动性/对称性检查、固定工况和最终状态；`matlab.log` 与 `.mat`、`.csv` 留在同一目录。“终止”只针对本界面启动的 MATLAB 进程，未完成数据不验收。

“波形与结果”画两侧桥电压和端口电流，可看全程或最后一个 10 µs 周期。**桥电压不是原边绕组电压**，因为中间有 35 µH 外串电感；四端点绝对电压另保存在同次运行的 `_vterm.csv`，后续参数识别须用正确端口定义。此界面目前是仿真入口和观测器，**不自动声称完成三电容辨识**。

## 检查与边界

不启动 MATLAB 的输入/归档数据检查：

```powershell
& 'D:\HFT_AI\envs\hft-ident\python.exe' 'D:\高频变压器\hft-worktrees\experiments\experiments\workflow1_port_online_identification_20260923\WF1_SIM_GUI_20261022\app.py' --self-test
```

已知研究边界：电容是窗口内模型，不能冒称整机电容真值；磁 `R/L` 仅在 100 kHz 求场；5 ns 求解器会改变快速尖峰；同一数值网络的电流对应不等于实物验证。请读 [2026-10-21 进展报告](../WF1_JOINT_DEBUG_PROGRESS_REPORT_20261021.md) 和 [LAB34](../LAB34_DISCRETE_4T_MATCH_20261020/REPORT.md)。新矩阵必须是**同一节点顺序和参考定义**；形状、对称性及被动性检查不能证明这种语义一致。

本前端的 10 µs 真实 MATLAB 冒烟测试结果见 [SMOKE_TEST_20261022.md](SMOKE_TEST_20261022.md)。
