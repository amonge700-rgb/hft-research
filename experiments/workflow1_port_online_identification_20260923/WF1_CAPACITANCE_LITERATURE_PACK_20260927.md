# 工作流一：高频变压器电容模型与端口在线辨识文献包

检索日期：2026-09-27。用途：冻结 EXP-033 之前的模型与测量协议对照。以下“未见”只表示已核对页面或摘要中未报告，不能当作全文没有该内容。

## A. 必读模型基线

| 优先级 | 文献 | 已核对内容与对照作用 | 获取状态 |
|---|---|---|---|
| A1 | C. Liu et al., *Experimental Extraction of Parasitic Capacitances for High-Frequency Transformers*, IEEE TPEL 32(6), 4157–4167, 2017. DOI: 10.1109/TPEL.2016.2597498. https://doi.org/10.1109/TPEL.2016.2597498 | `Cp/Cs/Cps` 特征频率提取；我们旧实验的直接来源。需核对端口终止和 TC 零点公式适用范围。 | 元数据/摘要已核对；工作区有复现记录；原文全文待核对。 |
| A2 | C. Liu et al., *Wideband Mechanism Model and Parameter Extracting for High-Power High-Voltage High-Frequency Transformers*, IEEE TPEL 31(5), 3444–3455, 2016. DOI: 10.1109/TPEL.2015.2464722. https://doi.org/10.1109/TPEL.2015.2464722 | 宽频机理和接地边界对比；核对三电容是否随端子配置变化。 | 元数据已核对；工作区有表格复现；原文全文待核对。 |
| A3 | H. Zhang et al., *Two-Capacitor Transformer Winding Capacitance Models for Common-Mode EMI Noise Analysis in Isolated DC–DC Converters*, IEEE TPEL 32(11), 8458–8469, 2017. DOI: 10.1109/TPEL.2017.2650952. https://peeprlgator.github.io/Shuo.Wang/publicationattachments/Two-Capacitor%20Transformer%20Winding%20Capacitance%20Models%20for%20Common-Mode%20EMI%20Noise%20Analysis%20in%20Isolated%20DC%E2%80%93DC%20Converters.pdf | 双电容共模等效、参数测量及多隔离变换器适用条件；应作为共模预测基线。 | 作者公开全文已找到，需逐式精读。 |
| A4 | C. Østergaard et al., *Calculation of Planar Transformer Capacitance Based on the Applied Terminal Voltages*, COMPEL 2020. DOI: 10.1109/COMPEL49091.2020.9265797. https://findresearcher.sdu.dk/ws/portalfiles/portal/183171283/Calculation_of_Planar_Transformer_Capacitance_Based_on_the_Applied_Terminal_Voltages_eXpress_approved_2.pdf | 电容等效值依赖端子施压方式；给出实物、FEM 和能量法对照。直接用于设计离线标定接法。 | 大学公开全文已找到。 |
| A5 | H. Y. Lu et al., *Measurement and Modeling of Stray Capacitances in High Frequency Transformers*, PESC 1999, 763–768. DOI: 10.1109/PESC.1999.785596. https://scholars.cityu.edu.hk/en/publications/measurement-and-modeling-of-stray-capacitances-in-high-frequency-/ | 早期动态电路模型和电容测量基线；提醒不能把多支路电容图称为新概念。 | 大学机构页及摘要已核对；全文待核对。 |

## B. 共差模与 DAB 最近邻工作

| 优先级 | 文献 | 已核对内容与对照作用 | 获取状态 |
|---|---|---|---|
| B1 | *Impacts of Capacitive Effects on Mode Coupling in a High Frequency Transformer – Application to a Dual Active Bridge*, ECCE 2026, paper 2564. https://epapers2.org/ecce2026/ESR/paper_details.php?paper_id=2564 | 会议录用摘要已明确提出电容矩阵不对称引起差模到共模耦合，DAB 与 PCB 布局影响，且声称实测验证；与我们的模型主张高度重叠。 | 只找到录用摘要，全文和作者信息待获取。不能从摘要断言其未做在线辨识。 |
| B2 | *Analysis of Conducted EMI for Dual Active Bridge DC-DC Converter in an Electric Traction Application*, PEMD 2024. DOI: 10.1049/icp.2024.2189. https://ris.utwente.nl/ws/portalfiles/portal/466057992/Analysis_of_conducted_EMI_for_dual_active_bridge_DC-DC_converter_in_an_electric_traction_application.pdf | 已包含绕组内/跨绕组电容、器件寄生和机壳路径，比较 DAB 共模/差模传导 EMI。用于分清变压器电容与器件/布局电容。 | 大学公开全文已找到。 |
| B3 | *Study on Common Mode EMI Characteristic Modeling Method of Planar Transformer*, IEEE PEAS 2023. DOI: 10.1109/PEAS58692.2023.10395505. https://ieeexplore.ieee.org/document/10395505/ | 共模端口有效电容与插入损耗模型，实测验证；可作为 CM-only 简化基线。 | 出版社摘要已核对，全文待核对。 |
| B4 | Ansys Q3D, *Differential Pair Matrix Reduction in 2D Extractor*. https://ansyshelp.ansys.com/public/Views/Secured/Electronics/v242/en/Subsystems/Q3DExtractor/Content/Q3D/TNMatrixReductionDiffPairMatrixReduction.htm | Maxwell 电容矩阵到共差模矩阵的转换已有成熟定义；对称结构下转换耦合消失。属于方法基础，不作为论文创新。 | 官方技术文档可读。 |

## C. 测量协议和跨模型验证

| 优先级 | 文献 | 已核对内容与对照作用 | 获取状态 |
|---|---|---|---|
| C1 | S. Arumugam et al., *Experimental Validation of Using Frequency Response Analysis Method in Measuring Interwinding Capacitance of Power Transformers*, Engineering Reports 1(5), e12079, 2019. DOI: 10.1002/eng2.12079. https://onlinelibrary.wiley.com/doi/full/10.1002/eng2.12079 | 端子接法、激励和系统函数影响跨绕组电容灵敏度；可用于设计离线独立真值和接地边界实验。 | 开放全文可读；对象是工频电力变压器，应说明尺度差异。 |
| C2 | A. Arshad et al., *A Complete Impedance-Based Characterization of a High-Frequency Transformer in Triple Active Bridge Converters for EV Onboard Chargers*, Energies 19(11), 2547, 2026. https://www.mdpi.com/1996-1073/19/11/2547 | 采用宽频开短路阻抗分析和仪器 open/short/load 校准；用于离线独立参数参考及测量链要求，不是自然边沿在线方案。 | 期刊全文可读。 |

## 现阶段判定

1. “四端子/多支路电容拓扑”和“共差模转换”已有充分先例，不能单独宣称原创。
2. 可检验的论文贡献应放在：正常 DAB 开关边沿下低维在线估计、测量链及接地回路不确定度、频点/模态信息选择、不可辨识拒绝更新、未参与拟合工况预测。
3. `Cps` 不是不依赖接法的唯一实体值。每个等效参数必须附有端子参考、频率范围、接地条件和测量定义。
4. EXP-033 的公平基线至少应包括 Liu 三电容、Zhang 双电容共模等效、一个四端子电容矩阵模型，以及零更新。模型复杂度相同预算下比较 held-out 端口和机壳回流预测。

## 下一步阅读顺序

先精读 A3、A4、B2，建立可实现的电路与测量接法表；同步寻找 B1 全文。随后精读 A1/A2 原文核实公式边界。完成后冻结 EXP-033 契约。所有全文获取应通过出版社或作者/机构开放版本。
