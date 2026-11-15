# LAB51 预注册计划：以跨事件预测风险替代 Fisher 事件选择

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: plan + run
- Origin Date: 2026-11-05
- Verification Status: UNVERIFIED（运行前计划）
- Version Label: lab51_plan_v1

## 唯一问题

在完全相同的正常 DAB PWM 波形、经典三电容估计器和固定采样预算下，**不依赖参数真值的跨事件预测风险选择器（CEPR）**，能否稳定优于 Fisher D-opt 事件选择？

这里替换的是 Fisher 作为“选择哪些自然沿”的决策器；Fisher 仍保留为诊断量和强基线，不删除。

## 冻结输入与数据隔离

- 复用 LAB49 的 `raw/ports_5ns.csv`、`raw/ports_2ns.csv` 及对应 background 文件，不重新运行 COMSOL/Simscape。
- 50–60 us、60–70 us：选择和拟合开发区。
- 70–80 us：最终留出区，选择器不可读取。
- 候选事件类型固定为 `primary_rise`、`primary_fall`、`secondary_rise`、`secondary_fall`。
- 每个选择器选 2 类事件；每类使用两个开发周期中的重复事件。
- 主预算固定为 160 个时间点；两电流通道均使用，因此回归行数为 320。
- 估计脚本不读取三电容真值；真值仅在独立评分脚本中出现。

## 方法

| 方法 | 选择规则 | 选择时读取开发区电流 | 读取真值 |
|---|---|---:|---:|
| Fixed-E3 | 固定 `primary_rise + secondary_fall` | 否 | 否 |
| All-E5 | 四类事件全部使用，仍为 160 点 | 否 | 否 |
| Random-2 | 六个二事件类型组合等概率结果全保留 | 否 | 否 |
| Fisher-D | 对三电容列消除每个事件窗磁初态 nuisance 后最大化 log-det | 否 | 否 |
| CEPR | 两折跨周期：一周期拟合，另一周期四类事件预测；按最坏事件相对误差、总体相对误差字典序最小化 | 是 | 否 |

CEPR 直接优化工程任务“选中事件能否解释未选事件”，避免把名义三电容模型内的信息量自动等同于模型外预测能力。它不是神经网络；若这一层简单替代都不能超过 Fisher，不进入 DeepSets/Set Transformer。

## 评价与预注册判据

主评价：

1. 70–80 us 全周期电容增量相对误差；
2. 70–80 us 具有完整 `[-350,+450] ns` 窗口的自然沿之最坏电容增量相对误差（周期末 `secondary_rise` 因后窗越界预先排除）；
3. 三电容最大相对误差（仅评分脚本）；
4. 100 个同源带限噪声种子的 P50/P95；
5. 5 ns/2 ns 选择一致性和性能稳定性。

“可替代 Fisher”的第一阶段通过门槛：CEPR 在 5 ns 和 2 ns 上同时满足：

- 全周期电容增量误差 P95 至少比 Fisher-D 低 10%；
- 三电容最大相对误差 P95 至少比 Fisher-D 低 10%；
- 相对 All-E5 的上述两项不得恶化超过 10%；
- 100 次均为秩 3，不通过拒绝样本制造低误差。

若未通过，保留结果并判断是样本不足、CEPR 风险定义无效，还是三电容模型失配主导；不得直接增加神经网络层数。

## 正式命令

```powershell
& 'D:\高频变压器\.venv-gnn\Scripts\python.exe' scripts\run_selector_benchmark.py --noise-trials 100 --budget 160
& 'D:\高频变压器\.venv-gnn\Scripts\python.exe' scripts\score_results.py
```

## 本轮边界

- 这是已有数值数据上的内部方法验证，不是实物在线辨识证明。
- 不运行新的 COMSOL 场解；只有本实验显示现有样本不足以区分选择器时，下一 LAB 才补多工况 MATLAB/COMSOL 数据。
- 不训练 GNN、TCN、Set Transformer。

