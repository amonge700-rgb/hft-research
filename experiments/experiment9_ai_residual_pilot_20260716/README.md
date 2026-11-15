# EXP-009：物理锚定频谱残差学习先导

本目录保存 512 个独立物理状态、2048 条记录上的 CUDA 残差学习实验。模型修正三参数物理反演的 `Delta log(Ls)` 与 `Delta log(Cps)`；插值测试中 `Cps` MAE 从纯物理的 3.584% 降至 MLP 的 1.018% 和 Spectral Perceiver 的 1.253%，分布偏移测试仍为 2.484%/2.827%。

- [实验记录](notes/ai_residual_pilot_record.md)
- [实验一至九总报告](../legacy_identifiability_20260706_20260717/报告/pdf/在线化实验一至九总报告.pdf)

边界：这是同源频域复杂前向模型上的接口与方法先导，不替代 FEM、跨求解器或硬件验证。
