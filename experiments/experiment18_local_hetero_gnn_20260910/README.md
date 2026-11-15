# EXP-018：局部耦合扰动下的逐匝异构 GNN

本实验比较同质 FALCON、分型图网络和 edge-centric 异构图网络。局部残差任务上，edge-centric 相对 FALCON 的端口与节点误差分别改善 4.84% 和 5.58%，但跨绕组边电流误差恶化约 1.65%，局部峰值定位仍弱。

- [实验报告 PDF](output/pdf/EXP018_report.pdf)
- [LaTeX 报告源文件](report/EXP018_report.tex)

结论只支持“异构关系对局部扰动传播有有限价值”，不支持异构 GNN 全面占优或真实缺陷定位已经解决。
