# 前端联仿链路冒烟测试（2026-10-22）

目的仅是验证本地前端所调用的**文件复制、MATLAB 批处理、端口导出和 CSV 解析**；不是新的辨识实验，不比较三电容，不把 10 µs 当稳态。

输入：归档 LAB33 的三份默认矩阵。`app.py --self-test` 返回 `SELF_TEST_OK matrices=3 archived_samples=16001`；同一 `prepare_run` 将 6 个模型文件、设计表、Simscape 组件、两个 MATLAB 脚本及三份矩阵复制到独立目录 [`runs/20261022_090046_a64557`](runs/20261022_090046_a64557)。预检查包括矩阵尺寸、有限数值、对称性与被动性；输入来源和 SHA-256 记在该目录 `manifest.json`。原 LAB33 文件未在本测试中写入。

以该独立目录为 MATLAB 工作目录，执行前端所生成的命令：

```text
F:\Matlab\bin\matlab.exe -batch "wf1_stop_s=10e-6;wf1_local_dt=5e-9;wf1_export_nodes=true;run_closedloop_once;wf1_input_mat='closedloop_10us_5ns_ports_nodes.mat';export_closedloop_ports"
```

MATLAB 退出码 **0**，依次报告 `WF1_SOLVER_RETURNED n=2005 end=1e-05`、`WF1_NODE_EXPORT n=2001 shape=2001x58`、`WF1_CLOSEDLOOP_OK`、`WF1_TERMINAL_CSV_OK n=2001` 与 `WF1_EXPORT_OK n=2001`。两份输出 CSV 均由 Python 重新读取：端口文件 **2001×5**，四端点文件 **2001×5**，时间覆盖 0–10 µs。桥电压绝对峰值约原边 **380.09 V**、副边 **309.31 V**，原边电流绝对峰值 **1.55 A**，副边绝对峰值 **28.01 A**。该副边峰值出现在 `t=0` 初始化点，不能报告为持续工作电流；归档 LAB33 已单独说明这一点。求解器还有模型悬空连线、Variable Time Delay 缓冲区自动增至 2048 等警告；本次命令完成不等于模型全部警告已消除。

**验收：** 前端的真实 MATLAB 调用和导出路径已通过这一短程端到端测试；图形界面的按钮和窗口交互尚未由自动 UI 测试逐个点击，不能称已完成 GUI 交互自动化验收。80 µs 联仿沿用 LAB33 已归档成功记录，本文没有重跑。当前 GUI 在求解期间显示真实日志、阶段和耗时；Simscape `sim()` 调用返回前不输出连续波形，所以界面不会伪造实时电流动画或完成百分比，波形在求解结束后显示。
