## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run + validate
- Origin Date: 2026-11-06
- Verification Status: UNVERIFIED（运行前）
- Version Label: lab58_plan_v1

# LAB58：无真值时延残差剖面与测量增益联合校准

## 假设

正常 PWM 多事件方程的拟合残差可在不读取电容真值的情况下定位副边电压/电流通道时延；时延校正后，再以同一残差联合校准原副边与原边增益，可恢复三电容辨识。

## 设计

- 数据：LAB57 的 4 个 OOD 独立物理配置，每配置 10 个确定性噪声种子。
- 预算：B=160，5 个自然换流沿，严格唯一绝对采样时刻。
- 时延残差剖面：`[-15,15] ns`，步长 `0.25 ns`。
- 联合校准：不使用电容真值；在残差最小准则下，对原边增益、副边增益和时延进行两轮坐标剖面。
- 真值只在所有参数选定后用于报告估计误差。

## 预注册门槛

1. 时延估计绝对误差中位数不超过 1 ns。
2. 联合校准后三电容最大相对误差 P95 不超过 5%。
3. 相对未校准全测量链基线，P95 至少降低 10 倍。

