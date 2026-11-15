## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run
- Origin Date: 2026-11-05
- Verification Status: UNVERIFIED（运行前）
- Version Label: lab55_plan_v1

# LAB55：正常 PWM 多沿连续预算融合

## 目标

在固定 40/80/160 时刻预算下，为 5 个自然换流沿分配连续采样权重，直接追求三电容 `Cp/Cs/Cps` 的低误差和跨工况稳定性。研究问题不再表述为替代某个既有选择准则。

## 设计

- 数据沿用 LAB52 的 12 个独立 MATLAB/Simscape 闭环锚点及 LAB53 的严格分组：train 180、val 60、test 60、OOD 60。
- 32 组预注册预算分配：均匀、单沿强调、双沿强调、确定性 Dirichlet 分配；每个沿至少 4 个时刻，防止完全丢失某类事件。
- 用三电容最大相对误差训练任务风险回归器；推理输入只有事件特征、预算和候选权重，不读取电容真值。
- 5 个随机初始化组成预测集成；比较学习权重、全沿均匀权重、固定双沿强调和候选库 Oracle 上界。

## 成功判据

- 360×3×32 个任务误差全部有限；训练、验证、测试、OOD 按基础配置隔离。
- 学习权重在 test 和 OOD 至少不劣于均匀融合，且不能出现前一版硬选择的灾难性长尾。
- 若不能稳定超过均匀融合，结论应保留均匀融合为当前方案。

## 正式命令

```powershell
& 'D:\高频变压器\.venv-gnn\Scripts\python.exe' scripts\run_continuous_fusion.py --seeds 5 --epochs 250
```
