# 可复用模型检索（2026-10-13）

## 检索结论

找到可审计的开源工具和 COMSOL 官方教程，尚未找到能够直接替换全部逐匝 C/L、且已验证本项目几十 MHz PWM 内部响应的公开教师数据集。公开来源不自动意味着对我们的几何、材料和频带正确。

| 候选 | 源码/许可 | 可复用部分 | 本轮结论 |
|---|---|---|---|
| [FEMMT](https://github.com/upb-lea/FEM_Magnetics_Toolbox) | Python、Gmsh/GetDP 源码；GPLv3 | 轴对称多绕组磁频域、损耗、L 矩阵，静电/等效电容模块 | 最适合后续独立求解器交叉检验；本轮没有安装或运行 |
| [Guillod MATLAB 磁性元件工具箱](https://github.com/otvam/magnetic_components_toolbox_matlab) | MATLAB；BSD-2-Clause | 电感矩阵、磁场和频变绕组损耗的半数值算法 | 可对照磁侧量级；不提供本项目所需完整电容场教师 |
| [FEMM mytransformer](https://www.femm.info/doku/doku.php?id=mytransformer) | 官方脚本与模型下载；FEMM 为 Aladdin Free Public License | 谐波磁场、阻抗和负载算法示例 | 老式 EI、均化绕组；不直接支持逐匝 C 与内部电场 |
| [COMSOL 轴对称近似三维电感](https://www.comsol.com/model/axisymmetric-approximation-of-3d-inductor-46611) | 商业 COMSOL 教程，可下载；不是开源软件 | RLC Coil Group、中点电位、磁电全场频域 | 已读取本机安装的 MPH，并据其方法构建本项目同几何独立锚点 |
| [COMSOL Circuit Extractor](https://www.comsol.com/model/extracting-electrical-circuits-from-electromagnetic-simulations-107641) | 商业 COMSOL 教程，不是开源 | R/L/C 提取与场—电路对照流程 | 可作后续流程参照，未声称其模型替代了本项目教师 |

## 已核查的一手依据

- [FEMMT 官方文档](https://upb-lea.github.io/FEM_Magnetics_Toolbox/intro.html)：磁频域、n 绕组 L、材料与损耗；磁求解当前不直接支持电压激励。静电接口已存在，不能据此默认已验证任意逐匝电容网络。安装还需要 ONELAB。
- 进一步接口检查：官方文档列出 `RectangularSolid` / `set_rectangular_conductor(thickness, width)`，矩形实心导体并非缺失功能；但模型组织依赖磁芯/绕组窗口，仍须核对能否表示本项目中心柱、任意局部匝坐标和相同参考边界，不可仅靠改匝数宣称完成对照。
- [FEMMT 许可证](https://github.com/upb-lea/FEM_Magnetics_Toolbox/blob/main/LICENSE)：GPLv3。
- [FEMMT 变压器示例源码](https://raw.githubusercontent.com/upb-lea/FEM_Magnetics_Toolbox/main/femmt/examples/basic_transformer.py)。
- [Guillod 官方仓库](https://github.com/otvam/magnetic_components_toolbox_matlab)：BSD-2-Clause、SRC-DCX 示例、磁性元件半数值建模。不是全电磁场/逐匝电容数据集。
- [COMSOL 6.4 RLC Coil Group 文档](https://doc.comsol.com/6.4/doc/com.comsol.help.acdc/acdc_ug_magnetic_fields.08.106.html)：匝截面电位为两端平均值；包含横向电流平衡；横向电流相对匝电流不小时，二维近似不成立，需要三维模型。
- [COMSOL 公共 Constraint API](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_api_general.47.22.html)：本轮用点式 V=0 约束保持中心参考面接地，同时不额外施加磁绝缘。

## 本轮实际复用

本机已有官方文件：

`F:/comsol/COMSOL64/Multiphysics/applications/ACDC_Module/Devices,_Inductive/axisymmetric_approximation_of_inductor_3d.mph`

已保存其来源哈希和 API 导出用于本地审查，未将其标为开源代码或已认证教师。借鉴的是 RLC 连接/电位/频域求解方法；本项目的 4+4 几何、理想材料及参考条件另行明确设置、求解和验证。没有执行未知第三方仓库代码。

另一个相关官方博客为 [变压器等效参数](https://www.comsol.com/blogs/computing-transformer-equivalent-circuit-parameters/)，其中旧 `model/101671` 链接本次不可用，不能宣称该变压器 MPH 已下载。

## 建议的复用动作（尚未执行）

先选定可追溯的闭合磁芯基准（官方变压器示例或实际样机），明确绕组坐标、介质/绝缘、屏蔽参考与材料数据，再用 FEMMT 和 COMSOL 在共同支持的假设下交叉核验。保留不同材料或几何造成的差异，不能靠调参强行匹配。当前中心磁柱教师可保留作理想方法基准，但不应以“多造同类标签”替代真实结构的对应验收。通过后再重建任务模态、PWM 有效带宽与 GNN 对照。
