# LAB60：IW/OW 三电容场模型更正与 56 端口电容矩阵验证报告

**执行日期：** 2026-11-10 至 2026-11-11
**对象：** 56 匝高频变压器二维 COMSOL 模型
**结论状态：** IW 与 OW 两套静电模型均已更正并完成 56 源扫频；结果已从“仅 IW、且绝缘介电常数未进入静电方程”推进到“IW/OW 分区矩阵均可用”。但 IW+OW 尚未被证明可直接相加为全装置真值，三电容降阶仍需下一实验完成。

## 1. 本次实际更正

| 项目 | IW | OW |
|---|---:|---:|
| 端子数 | 56 | 56 |
| 激励方式 | 56 个独立单位电荷源 | 56 个独立单位电荷源 |
| 静电求解 | Stationary Source Sweep | Stationary Source Sweep |
| 绝缘域数 | 56 | 56 |
| 绝缘相对介电常数 | 3.5 | 3.5 |
| 绝缘域物理节点 | Charge Conservation in Solids | Charge Conservation in Solids |
| 求解时间 | 25.768 s | 20.085 s |
| 输出矩阵 | 56×56 Maxwell 电容矩阵 | 56×56 Maxwell 电容矩阵 |

原模型虽定义了“导线外绝缘”材料（εr=3.5），静电接口却使用默认 `Free Space` 域方程；该节点固定使用 εr=1，材料介电常数不会自动生效。COMSOL 官方说明中，`Free Space` 对应真空本构，而固体介质应使用 `Charge Conservation in Solids`。本次在 IW/OW 的 56 个绝缘域分别加入该节点，其他自由空间域保持原设置。

参考：

- [COMSOL 6.4 Electrostatics Theory](https://doc.comsol.com/6.4/doc/com.comsol.help.acdc/acdc_ug_electric_fields.07.004.html)
- [COMSOL 6.4 Electrostatics Interface](https://doc.comsol.com/6.4/doc/com.comsol.help.acdc/acdc_introduction.02.07.html)

## 2. 数值验证结果

| 指标 | IW εr=3.5 | OW εr=3.5 | 判定 |
|---|---:|---:|---|
| 电压样本矩阵条件数 | 94.651 | 115.475 | 可逆、数值可用 |
| 电荷重构相对 Frobenius 误差 | 1.42×10⁻¹⁵ | 1.61×10⁻¹⁵ | 通过 |
| 电容矩阵对称性相对误差 | 7.54×10⁻¹¹ | 3.15×10⁻¹⁰ | 通过 |
| 场能量/电荷能量最大相对误差 | 6.26×10⁻¹⁰ | 3.95×10⁻⁹ | 通过 |
| 最小特征值 | 4.608 pF | 3.777 pF | 正定，通过 |
| 对角元范围 | 93.793–230.026 pF | 123.778–230.026 pF | 合理 |
| εr 修正相对真空矩阵变化 | 38.49% | 37.91% | 影响显著 |
| 对角元平均倍率 | 1.3835 | 1.3653 | 绝缘不可忽略 |
| 自动矩阵检查 | PASS | PASS | 通过 |

这说明“电容仍是 IW-only”不仅影响覆盖范围，原先 εr 未进入方程也会造成约 38% 的矩阵级变化。因此，本次更正是必要的，不是格式性修改。

## 3. 独立保存后结构复核

2026-11-11 使用 COMSOL 6.4 重新载入 `IW_56turn_charge_sweep_epsr35_corrected.mph`，确认：

- 静电接口含 56 个 `DomainTerminal`；
- 含 `Insulation epsr=3.5`，类型为 `ChargeConservationSolid`；
- 研究 2 与对应解 2 均保存在模型中；
- 未再出现“材料介电常数被 Free Space 忽略”的物理警告。

模型仍报告两项非阻断性提示：边界层网格为避免低质量单元而局部减薄至目标厚度的 46%，以及一个空等值线绘图。二者不改变本次已求得的 56×56 静电矩阵，但前者应在绝对值精度研究中通过网格收敛复算。

## 4. IW 与 OW 能否直接相加

已生成 `IW_PLUS_OW_EPSR35_NAIVE_SUM_CANDIDATE_56x56.csv` 作为诊断候选。它保持近似对称且最小特征值为 8.391 pF，但**不得作为全装置电容真值**，原因是：

1. IW 与 OW 的端子顺序虽已按模型谱系对齐；
2. 两模型的接地边界集合不同；
3. 两个空间分区是否严格互补、是否共享同一电势参考，尚未用同一全域模型验证；
4. 在未排除交叉场能量重复计数或漏计之前，矩阵相加只有诊断意义。

## 5. 异常与失败记录（保留，不静默覆盖）

- 首次 OW 批量导出因 `mphglobal` 对 cell 表达式的返回方式，仅得到 56×1；随后逐端子提取，获得正确 56×56。原始 `ow_sweep_status.txt` 与修正后的 `ow_extract_status.txt` 均保留。
- 单客户端 COMSOL Server 在首次提取后退出；改为 multi-client 启动后完成后续实验。
- 旧 MATLAB 对中文路径写入失败；建立英文目录联接 `D:\HFT_WORKSPACE_ALIAS` 后运行。
- 首次尝试的物理特征名 `ChargeConservationInSolids` 不存在；依据 COMSOL 6.4 安装文件确认实际 API 类型为 `ChargeConservationSolid` 后成功重跑。
- Python 解释器不可用；全部正式分析改由 MATLAB 完成，Python 草稿脚本保留但未运行。
- 首次 IW 读取 CSV 时对表头重复扣除一行；改为按实际矩阵尺寸判断后重算。

## 6. 当前完成度与下一门槛

**已经完成：**

- IW/OW 原始模型保留；
- 两套模型均加入正确的介质域本构；
- 两套 56 源静电扫频均完成；
- 两个 56×56 Maxwell 电容矩阵均通过重构、对称性、正定性和能量一致性检查；
- 保存后的 IW 模型完成独立结构复核。

**尚未完成：**

- 用统一参考、统一外边界的全域模型验证 `C_full ≈ C_IW + C_OW`；
- 将 56 端口矩阵按一次/二次绕组电势约束降阶成目标三电容（绕组内、绕组间、对地）的唯一、可复现实验定义；
- 网格收敛、外边界距离收敛以及对三电容结果的误差条带；
- 把修正后的三电容送回周期波傅里叶、自然上升沿和时域辨识三条路线做端到端闭环。

因此，正常工况三电容辨识的“场模型底座”已经补全；全任务还差“统一全域组合验证 + 三电容降阶 + 三路线闭环”三个关口。

## 7. 关键交付物

- `IW_56turn_charge_sweep_epsr35_corrected.mph`
- `OW_56turn_charge_sweep_epsr35_corrected.mph`
- `IW_EPSR35_MAXWELL_C_56x56.csv`
- `OW_EPSR35_MAXWELL_C_56x56.csv`
- `IW_EPSR35_VALIDATION_SUMMARY.json`
- `OW_EPSR35_VALIDATION_SUMMARY.json`
- `IW_PLUS_OW_EPSR35_NAIVE_SUM_CANDIDATE_56x56.csv`（仅诊断）
