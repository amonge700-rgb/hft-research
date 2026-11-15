# 工作流一：四端子电容模型文献缺口初查

日期：2026-09-27。性质：定向初查，不是系统综述；ECCE 2026 目前仅核对到会议录用摘要，尚未核对全文。

## 直接相关证据

1. ECCE 2026 录用摘要，*Impacts of Capacitive Effects on Mode Coupling in a High Frequency Transformer – Application to a Dual Active Bridge*：已经讨论电容矩阵不对称导致差模激励产生共模电流，并在 DAB 场景中做仿真和实测。https://epapers2.org/ecce2026/ESR/paper_details.php?paper_id=2564
2. Ansys Q3D 文档，*Differential Pair Matrix Reduction in 2D Extractor*：Maxwell 电容矩阵到差模/共模坐标的转换及对称结构下模态耦合为零，是已有方法，不应作为独立创新。https://ansyshelp.ansys.com/public/Views/Secured/Electronics/v242/en/Subsystems/Q3DExtractor/Content/Q3D/TNMatrixReductionDiffPairMatrixReduction.htm
3. PEMD 2024，*Analysis of conducted EMI for dual active bridge DC-DC converter in an electric traction application*：DAB EMI 模型已包括绕组内、跨绕组、器件和机壳寄生电容，并比较共模/差模传导发射。https://ris.utwente.nl/ws/portalfiles/portal/466057992/Analysis_of_conducted_EMI_for_dual_active_bridge_DC-DC_converter_in_an_electric_traction_application.pdf
4. Arumugam et al., 2019，*Experimental validation of using frequency response analysis method in measuring interwinding capacitance of power transformers*：端子接法、激励和系统函数影响跨绕组电容测量灵敏度；实物验证采用离线 FRA。https://onlinelibrary.wiley.com/doi/full/10.1002/eng2.12079

## 对 4T-MCB 提案的修正

四端子电容图、非对称矩阵及共差模转换属于已有知识基础。当前不能以“支路比 Liu 多”或“首次发现模态转换”为创新。论文的待检验主张应改为：针对自然开关边沿，从端口观测中在线估计可辨识的低维电容组合，显式校准测量链和接地回路，在信息不足时拒绝更新，并对未参与拟合的共模回流和接地边界作预测。

## EXP-033 前必须补的证据

- 取得并通读 ECCE 2026 正文，逐项比较网络支路、参数提取方式、是否在线、是否自然边沿、测量链校准和跨边界预测；目前仅有摘要，不可断言其未做在线辨识。
- 找到至少两种已发表四端子或电容矩阵模型，按同一可测端口量、参数预算、接地条件公平实现基线；Liu 三电容仅作为简化基线。
- 确定哪些电容组合在四端子电压、电流和独立机壳回流电流下可辨识；若无独立回流测量，不能将计算出的共模线性组合称为新增信息。
- 记录具体实物接地拓扑、探头输入电容、CMRR、频响和相位误差；这些可能与待估电容同量级。

## 下一动作

先做“模型与测量协议对照表”，再冻结 EXP-033 的参数集和验收门槛。若 ECCE 2026 全文尚不可得，明确标为待核对，不以未读全文的假定确立新颖性。
