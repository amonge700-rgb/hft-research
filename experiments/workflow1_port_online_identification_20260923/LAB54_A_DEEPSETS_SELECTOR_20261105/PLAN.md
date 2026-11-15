# LAB54：以 DeepSets 学习型事件选择器替代 Fisher 的验证

## 假设

事件级局部噪声与波形形状能预测“哪两个自然换流沿在固定预算下带来最小三电容误差”。DeepSets 对事件顺序不敏感，适合从候选事件集合输出逐事件分数。

## 训练与盲测

- 输入：LAB53 每例 5×15 个不含电容真值的事件特征。
- 标签：训练集内由三电容评分得到的 Oracle 最优二事件组合；真值只参与监督标签和最终评分，推理端不读取真值。
- 每个预算 40/80/160 独立训练；5 个随机初始化。
- 基础配置严格分组：train=cfg01–06，val=cfg07–08，test=cfg09–10，OOD=cfg11–12。
- 评价：最大三电容相对误差 P50/P95、与 Oracle 的组合一致率/Jaccard，并与 Fisher-D、CEPR、All-E5 对照。

## 成功判据

- 15 个模型训练均有限收敛且可复现。
- 学习型方法在 test/OOD 至少一个预算的 P95 优于 Fisher-D，才可称为“有替代迹象”；否则结论为尚不能替代。

## 正式命令

```powershell
& 'D:\高频变压器\.venv-gnn\Scripts\python.exe' scripts\train_deepsets.py --seeds 5 --epochs 250
```
