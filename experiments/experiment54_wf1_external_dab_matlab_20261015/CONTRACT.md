# EXP-054｜外部 DAB 模型接入与三电容在线辨识

2026-10-15 状态：**模型接入/能力核查中，尚无新辨识结果。** 仅属工作流一。

## 冻结问题和边界

在同一高频变压器的单一正常 DAB 工况中，不加诊断扰动、不重接线，仅用原始端口电压、电流估计 `Cp, Cs, Cps`。统一端口形式为 `Y_C(jω)=jω[[Cp+Cps,-Cps],[-Cps,Cs+Cps]]`。原副边电压方向、公共参考、夹具对地电容、磁支路须在拟合前登记。参数标签只用于评分；在线估计器不能读取生成器内部电容值、`Yfull-Ymag` 残差或理想激励。若不可辨，报告失败方向，不改为 `Cx`。

## 设置、出处、原验证对象、改动和边界

| 设置 | 出处与原验证对象 | 本实验改动 | 适用边界 |
|---|---|---|---|
| MATLAB R2021b + Simulink/Simscape/Specialized Power Systems | 本机 2026-10-15 批量启动与许可检查 | 装载外部 DAB 示例，导出四桥端电压和两侧端口电流 | 软件可用不等于模型真实 |
| MathWorks [Auto PID Tuning for Dual Active Bridge](https://github.com/mathworks/auto-pid-tuning-for-dual-active-bridge/tree/R21a)，`R21a` 提交 `7b6a5b8966660e3d039a695233ab8c213ebd3557`；原工作验证 DAB 电路与在线控制器整定 | 核实开关级和四端节点后，在另存副本加入三电容与探针 | 官方来源不保证 MHz 边沿、电容寄生和传感器已验证；若是平均模型则拒用 |
| [Plexim 官方 DAB 示例](https://docs.plexim.com/plecs-demos/power-supplies/dual-active-bridge-converter/)；原工作展示 95/380 V、250 kHz 双桥控制与负载步进 | 未来按同定义做第二平台复核 | 本机未发现 PLECS；原示例未声称绕组电容已验证 |
| Liu IC/TC 和 Musznicki 三接线脉冲，详见 [WF1 双锚点计划](../workflow1_port_online_identification_20260923/DUAL_ANCHOR_PLAN_20261015.md)；原工作离线提取三电容 | 同器件独立离线参考和基线 | 不将离线数据/真值喂给在线估计器 |

## 依次执行的门槛

1. 取得 `R21a` 原始文件并记录 SHA-256、MATLAB 版本、许可证。不能把自建 EXP-014 `.slx` 当外部源。
2. 未改模型先运行，确认实际开关边沿、四桥端电压、两侧绕组电流、时间步长和功率平衡可读。若不能分辨边沿则不进入 pF 测试。
3. 同一端口参考下接入明确标值的 `Cp, Cs, Cps` 并另存；冻结磁支路、开关输出电容、死区、对地/夹具支路。严格混淆则报结构失败。
4. 锁定一个自然运行工况；单边沿、双边沿、整周期分别评估，但同一波形的 FFT 与时域特征不能重复计权。报告三电容 Jacobian 的奇异值、投影干扰参数后的信息、留出波形误差、参数误差与拒识率。
5. 第二平台仅按相同器件、端接、带宽和评分复核。跨平台一致不能代替同一实物独立离线参考。

验收承接 WF1 计划：被接受样本每电容相对误差 P95 ≤10%，留出端口波形白化 RMS ≤1.3，错误接受率 ≤5%；同时报告接受率、计算延迟与零/低自然错时结果。先验区间和数据贡献分开。`Cp≈5.31 pF` 的 10% 预算约 `0.53 pF`，因此实物前需要可信的夹具/测量链去嵌。

## 当日核查与否定结果

- `F:/Matlab/bin/matlab.exe` 可批量运行，为 `9.11.0.1769968 (R2021b)`。许可测试：Simulink=1、`Power_System_Blocks`=1、Simscape=1；`license('test','Simscape_Electrical')=0` 的产品特征名检查不能代替实际模型测试。启动时存在过期 CasADi 搜索路径告警。
- 本机未发现 PLECS；既有 EXP-014 是项目自建模型，不算独立数据源。
- 用户提供的 R21a ZIP 已复制到本目录并解压至 `source/`；压缩包 SHA-256 为 `974FB787B713DAEEAFDD80221A712C45ED99453621953E754B7728D4FCFF8DF1`，453288 字节，未发现越界 ZIP 条目。模型 `.slx` 元数据标明保存版本 R2021a；压缩包内 README 却写“R2022 or newer”，版本声明不一致，实际兼容性以下面的加载/编译结果为准。压缩包无 README 所声称的 License 文件；本地研究副本不纳入 Git 跟踪，后续发布需核明许可。
- `DualActiveBridgePlant_CurrentCnt.slx` 的 `PreLoadFcn=DAB_DesignSheet`。已检查此 Live Script：设置 `Vin=380 V`、`Vout=300 V`、`Fsw=70 kHz`、`LTyp=35 µH`，并计算/绘图；未见网络、文件写入或系统命令。原模型在 R2021b **加载成功，SimulationCommand=update 成功**；这是编译门槛，不是时域仿真通过。
- 原拓扑包含两座全桥、理想变压器、串联漏感及直流链路电容。已有输出 `output1=Vpinv`、`output2=Vsinv`、`output3=CurrentSensor1`。接线追踪表明 `CurrentSensor1` 在原边桥和漏感之间，为原边绕组侧电流；另一个 `CurrentSensor` 在原边直流母线，为控制反馈电流，**不是副边绕组电流**。现有输出因此不足以直接做两侧端口电流联合辨识；必须在工作副本中增加副边电流测量，且标明对原示例的改动。
- 第一次 80 µs 原版波形冒烟测试返回 `WF1_SIM_FAIL`；执行命令仅保留了状态行，误滤掉 MATLAB 异常正文，因此**具体失败原因未知**。本次没有波形或参数辨识结果。根据实验执行规则，不自动重跑失败的运行；需先补全日志捕获并经用户决定后重试。此失败既不能证明模型不可用，也不能证明三电容不可辨。

## 2026-10-15 接续审计：单次重跑未进入仿真

- 用户确认后，对未改动的 R21a `DualActiveBridgePlant_CurrentCnt` 发起一次 80 µs 冒烟测试。命令计划使用 MATLAB `diary` 写入本目录的 `smoke_80us_20261015.log`，再加载和仿真原模型；未设置三电容或改动 `.slx`。
- MATLAB 在 `diary` 阶段即报“无法打开文件：权限被拒绝”并退出，退出码 1。目标日志文件没有产生；因此 `load_system`、`sim` 和任何波形导出均未执行。启动时大量过期 CasADi 搜索路径告警与退出时的 `Settings` 报错也出现在控制台，但不能据此判定原版 DAB 仿真失败。控制台输出被工具截断，完整异常仍未取得。
- 只读复核显示本目录存在且 Windows ACL 对 `CodexSandboxUsers` 和 `Authenticated Users` 均列有 Modify 权限；这不足以确认 MATLAB 子进程实际可写。中文路径兼容性、MATLAB 进程权限和启动配置仍是待区分的假设，不能把“权限被拒绝”单独归因于任何一个。
- 静态查看原版 `.slx` 配置：`StopTime=0.1`、`SolverName=ode23t`、`MaxStep=Tsw/50`，其中设计脚本给出 `Fsw=70 kHz`，故默认最大步长约 286 ns。`FullBridge.slx` 引用 MOSFET Switching 块；`DAB_PowerCircuit.slx` 引用 Ideal Transformer。即使原模型随后跑通，这一默认步长及理想磁件也不能直接支撑 40 ns 边沿或 pF 电容精度主张。

当时下一动作是换用纯 ASCII 日志路径，对同一未改原版模型做一次 80 µs 冒烟测试；该动作的结果记录如下。

## 2026-10-15 英文路径原版冒烟测试

- 用户再次确认后，改用 MATLAB 启动参数 `-logfile`，日志写入纯 ASCII 路径 `C:/Users/Administrator/.codex/visualizations/2026/09/23/01a0cbc5-c069-7080-bea9-65b689114b1d/wf1_smoke_80us_ascii_20261015.log`；未修改原 `.slx`、开关参数或电容。
- MATLAB 执行 `sim('DualActiveBridgePlant_CurrentCnt','StopTime','8e-5')` 后打印 **`WF1_SIM_OK t_end=8e-05 n_t=321`**。这证明原版模型的 80 µs 时域求解返回；仅有时间向量长度被打印，尚未保存或核验四端波形、电流方向、边沿时间分辨率和功率平衡，更没有运行三电容估计。
- 退出阶段出现“模型已改变，不能关闭”的警告，以及无法写入用户配置目录 `SLLibraryLinkageData/LibraryLinkageCache.mat` 的权限错误。约 5 分钟后 MATLAB 自行结束，最终进程退出码 **1**；最后又报无法访问 `C:/Users/Administrator/AppData/Roaming/MathWorks/MATLAB/R2021b/sl_toolstrip_plugins/preferences.json`。这是仿真成功返回后的退出/配置权限故障，不能把进程退出码 1 解释为 80 µs 求解失败。
- 完整原始日志保留在上述 ASCII 路径，40,583 字节，SHA-256 `EC4AD9C358D51B65583C02A8D0960D3D7954DE5769AAD7560A9B04C535427B75`。尝试以 PowerShell `Copy-Item` 将日志复制到本实验目录时，目标路径被运行环境拒绝写入；未强制升级权限或改写日志。本节保存可核查的关键原文与路径。
- 原 `.slx` 文件的修改时间仍为 2022-10-05；英文工作目录生成了 `slprj/` 与 `.slxc` 仿真缓存。原模型文件没有保存更改。

**当前阶段判断**：原版开关级 DAB 的“能否完成一次短时仿真”门槛已通过；“输出足以支撑自然 PWM 三电容在线辨识”尚未通过。80 µs 内返回 321 个时间点，仅从点数算出的平均间隔约 250 ns；实际最小步长和边沿附近采样尚未导出，不能据此断言已解析 40 ns 边沿。下一项必须是解决退出/缓存权限，并在工作副本中导出、核验两侧绕组端口电压与电流，而不是立刻声称三电容可辨。

## 2026-10-15 原模型 SimulationOutput 导出与通道审计

- 用户确认一次原模型导出后，在该 MATLAB 进程内临时设置 `MATLAB_PREFDIR` 到纯 ASCII 工作目录，未改变系统级环境或原 `.slx`。这一配置目录绕行来自 [MathWorks Support Team 的说明](https://www.mathworks.com/matlabcentral/answers/93696-how-do-i-change-the-matlab-preferences-directory-location)，官方同时注明它不是正式支持的常规工作流。此进程最终退出码 **0**。
- 执行同一 `sim('DualActiveBridgePlant_CurrentCnt','StopTime','8e-5')`，将返回的 `SimulationOutput` 保存至 `C:/Users/Administrator/.codex/visualizations/2026/09/23/01a0cbc5-c069-7080-bea9-65b689114b1d/wf1_raw_80us_20261015.mat`（193,944 字节，SHA-256 `FA84C7D4ED0C4E1A3A9F0CF30BF32A18F695AE5E894DB9CE425AA3EE5C0CE7BB`）。原始控制台日志为同目录 `wf1_export_80us_20261015.log`。
- 时间向量 `t_end=80 µs`、`n_t=321`；`diff(t)` 的中位和最大值均为 **285.714 ns**。报告的最小值约 `3.26×10^-20 s` 属数值近重合时刻，不能将其当作真实 40 ns 边沿分辨率。仅凭时点统计，还没有进行边沿局部采样核验。
- `SimulationOutput` 仅含 `logsout`、`simlog`、`tout`。保存后的 `logsout` 有 5 条：`FB`（6 点）、`error`（6 点）、`PWM1`（321 点）、`PWM3`（321 点）、`PSRatio`（321 点）；**没有 `Vpinv`、`Vsinv` 或任何绕组电流**。`simlog` 保存时警告数据实际记录在 Simulation Data Inspector（SDI）；在下一 MATLAB 进程中读取时为空。再启动后 `Simulink.sdi.getAllRunIDs` 返回 0，故先前物理记录不能跨进程直接恢复。
- 静态模型配置为 `SimscapeLogType=local`、`SimscapeLogToSDI=on`；这是物理日志没有随普通 MAT 保存的直接设置依据。原版模型虽把 `Vpinv/Vsinv` 接到示波器，当前导出链路却没有把它们交给在线估计器。下一步若要继续，应仅在内存中切换 Simscape 日志去向并对一次短时运行核对物理变量；任何传感器或电容加入均需在另存工作副本中进行。

**本轮否定结果**：原版 `logsout` 不是可用于三电容辨识的四端测量数据；该否定结果不能通过给控制信号换名字或在估计器中读取生成器内部量来规避。

## 2026-10-15 已保存控制通道的只读核验

- 未重新运行仿真；在新 MATLAB 进程中只读取上述 `wf1_raw_80us_20261015.mat`。`PWM1` 和 `PWM3` 各有 321 个时间点、12 次逻辑状态改变；`PSRatio` 有 5 次改变。两路 PWM 的首次跳变都在 3.57142857143 µs；在后续跳变中可见约 93–97 ns 的相对时间差，例如 `PWM1` 在 21.42857142857 µs 下降，`PWM3` 在 21.3313492063 µs 下降。此差值只是两条**控制记录**的观察，不是四桥臂实测导通错时，也不是原副边物理电压上升沿；不能据此声称存在所需的 20/30 ns 自然激励或第六可辨方向。
- 静态日志设置仍表明 Simscape 物理数据在 SDI 中而非普通 `logsout` 中。下一次短时运行若获确认，宜只在 MATLAB 内存中切换物理日志保存位置并检查节点与时间分辨率，原 `.slx` 不保存。若物理波形仍缺失，按否定结果停止该路径，不自动试错。

## 2026-10-15 原版模型物理日志单次导出

- 用户明确同意这**一次**物理量导出。执行前只在 MATLAB 内存中对原版 `DualActiveBridgePlant_CurrentCnt` 设置 `SimscapeLogType=all`、`SimscapeLogToSDI=off`，随后运行 `sim(mdl,'StopTime','8e-5')` 并将 `SimulationOutput` 保存为 MAT v7.3；没有保存 `.slx`，没有添加电容、探针或估计器。进程局部 `MATLAB_PREFDIR` 仍指向既有 ASCII 工作目录。MATLAB 打印 `WF1_LOG_CONFIG type=all sdi=off`、`WF1_SIM_OK t_end=8e-05 n_t=321`、`WF1_SIMLOG_CLASS simscape.logging.Node`、`WF1_SAVE_OK`，最终退出码 0。
- 原始文件：`C:/Users/Administrator/.codex/visualizations/2026/09/23/01a0cbc5-c069-7080-bea9-65b689114b1d/wf1_physlog_80us_20261015.mat`，1,391,075 字节，SHA-256 `FECD1167B101C3D3A9F73B326552B321992BB1C95158EB542D9C3589E5CAB7A0`；同目录 `wf1_physlog_80us_20261015.log` 是完整控制台日志。MATLAB 警告无法写原模型旁的 `.slx.autosave`；原 `.slx` 的修改时间仍是 2022-10-05 19:27:20 +08:00，当前 SHA-256 为 `A47360C05F0FF634FEF4F67330512CDC20BCC03284B355E85D9885FE17DBC477`，未见保存改动。
- 新进程重新载入保存的 MAT，Simscape 节点确有数据。原 `DAB_PowerCircuit` 已有传感器的 `Vpinv`：321 点、约 −380.196～380.165 V；`Vsinv`：321 点、约 −300.237～300.245 V；`CurrentSensor1`：321 点、约 −8.277～9.801 A（原边绕组侧）。`CurrentSensor` 是原边直流母线电流，不能替代副边绕组端口电流。另有 `Ideal_Transformer.i2` 内部模型变量，但并非已安装副边端口传感器；对本次数据逐点有 `CurrentSensor1 = Ideal_Transformer.i1` 且 `Ideal_Transformer.i1 + Ideal_Transformer.i2 = 0`，最大绝对差均为 0。**不可把内部 `i2` 当作独立实测通道输入在线估计器。**
- 两路桥端电压各找到 12 个幅度超过 100 V 的跳变。多数跳变记录为同一时间戳附近从约 `+380` 到 `−380 V`（或 `+300` 到 `−300 V`），相邻时间差仅 `3.26×10^-11`～`8.67×10^-10 ns`，是求解器事件两侧近重合的数值时间点，**不是纳秒级物理上升沿**。例如 `Vpinv` 在 21.4285714 µs 附近从 379.804 V 直接到 −380.196 V；`Vsinv` 在 21.3313492 µs 附近从 300.238 V 直接到 −299.763 V。还有一次 `Vsinv` 大跳变横跨 142.857 ns 的采样间隔，进一步说明不能用这些记录提取可靠的 40 ns 形状。整体时间间隔的中位和最大值仍为 285.714 ns。

**门槛结论**：原版 MathWorks R21a 模型现在能够导出可核查的开关级物理波形，但它现状下只有原边绕组侧电流传感器，理想变压器内部副边电流不构成第二个独立端口测量；桥端电压表现为数值瞬时跳变，不能代表待研究的有限 40 ns 上升沿及 MHz 寄生响应。因此，本次只通过“物理日志导出”门槛，**未通过三电容在线辨识输入与边沿保真门槛**，没有三电容估计结果，也不能据此判断 `Cp/Cs/Cps` 成功或失败。若继续，应在原模型的另存工作副本中明确有限边沿/寄生实现和两侧端口测量，并与文献及独立器件数据逐项对齐后才运行主线估计；不能把本次原版波形重新标注为实验验证。

## 接续实验前的器件与接线静态核查

- 直接读取原版 `Models/FullBridge.slx` 内的 `simulink/systems/system_root.xml`：四个开关 `High1/High2/Low1/Low2` 均引用 `ee_lib/Semiconductors & Converters/MOSFET (Ideal, Switching)`，其 `SourceFile=ee.semiconductors.mosfet_ideal.ps`，栅极是物理信号输入，当前实例参数有 `Rds=0.01 Ohm`、`Goff=1e-6 1/Ohm`、`Vth=2 V`。这些是原文件事实，不是通过本轮拟合得到的器件参数。[MathWorks 块文档](https://www.mathworks.com/help/simscape-electrical/ref/mosfetidealswitching.html)说明其阈值式理想开关行为；[MathWorks 器件选型说明](https://www.mathworks.com/help/simscape-electrical/ug/choose-semiconductor-block.html)将它与含结电容/电荷动力学的较高保真器件区分。故减小求解步长不能单独产生实物 40 ns 边沿。
- 直接读取原版 `Models/DAB_PowerCircuit.slx`：副边一个桥端节点同时连接 `Vsinv`、理想变压器副边端点和 `2ndFullBridge`；当前 `CurrentSensor1` 位于原边绕组串联支路。若另存工作副本添加副边电流传感器，应插在副边桥与理想变压器之间的串联支路，明确正方向并与原边电流在同一时间基比较；不得把 `Ideal_Transformer.i2` 直接命名为“测得的副边端口电流”。
- 一次 MATLAB 只读块枚举以进程退出码 1 结束，命令输出过滤导致异常正文未保留；没有启动仿真或改写模型。随后采用 `.slx` ZIP/XML 静态读取取得上述可复核配置，没有重试失败的 MATLAB 命令。下一次模型修改/运行单独审批中；截至本节**没有新仿真结果**。

## 用户决策：暂缓改模

- 用户在副边电流传感器副本实验的确认问题中选择“**先不修改模型，等确定真实开关器件**”。因此本实验不创建或运行改造版 DAB，也不把理想开关模型输出标为真实纳秒边沿。该决策覆盖前述待审批的单次传感器实验。
- 只读检索本工作流目录与 EXP-054 的研究材料，未找到已经冻结的实物桥臂开关器件型号、门极驱动和其可核查参数来源。要恢复下一次仿真，至少需明确与目标硬件一致的器件型号/模型来源、门极驱动或实测桥端边沿；否则任何 40 ns 边沿只是情景假设，不是“真实工况”。

## 2026-10-16 经用户确认的非理想开关副本实验（执行前契约）

用户随后明确同意**一次**仅更换开关的 80 µs 工作副本实验；这覆盖上述“暂缓改模”决策，但不授权增设电容、传感器或开展参数辨识。工作副本位于 `C:/Users/Administrator/.codex/visualizations/2026/09/23/01a0cbc5-c069-7080-bea9-65b689114b1d/wf1_refswitch_workcopy_20261016/`；原始 R21a 文件不修改。当前 D 盘 EXP-054 子目录拒绝新建二进制文件，因此原始 `.slx` 副本、运行脚本、完整日志和 MAT 波形保存在上述 ASCII 可写目录，本报告只记路径与结论。

开关参考 [Infineon IMW65R050M2H 数据表 Rev. 2.3](https://www.infineon.com/assets/row/public/documents/24/49/infineon-imw65r050m2h-datasheet-en.pdf)：650 V、`Rds(on)` 典型 50 mΩ、`Vth` 典型 4.5 V、`Ciss=791 pF`、`Crss=5.1 pF`、0–400 V 时间/电荷等效 `Coss=117 pF`，0/18 V 驱动。R2021b 内置 [N-Channel MOSFET](https://www.mathworks.com/help/simscape-electrical/ref/nchannelmosfet.html) 采用固定电容数据表参数化；[Gate Driver](https://www.mathworks.com/help/simscape-electrical/ref/gatedriver.html) 导通/关断阻抗均设为 5.5 Ω（器件内部 3.7 Ω + 数据表测试外部 1.8 Ω 的等效组合）。固定 `Coss` 是非线性输出电容的近似，不等于完整 `Coss(Vds)`；数据表 400 V、18.2 A 下的开关时间也不能直接当作本 DAB 波形的真值。

八个开关均通过同一个 `FullBridge.slx` 工作副本更新；保留原 DAB 控制、理想变压器、端口与负载。只将求解最大步长从 `Tsw/50≈286 ns` 改为 `5 ns` 以记录边沿，停止时间 `80 µs`，物理日志写 MAT。验收仅为：模型是否求解返回、桥端电压有无有限边沿、边沿附近采样及其时间；不宣称三电容可辨、实机真实性或第六电容方向。失败时保存第一条错误，不自动重试。

**第一次执行的否定结果（尚未仿真）**：脚本已在 MATLAB 内存中实例化四个新开关及门极驱动，但在给 `High1` 的功率端口接线时停止，错误为 `The second port already has a line connection`，出自 `connect_power` 第 73 行。未打印 `WF1_WORKCOPY_SAVED` 或 `WF1_SIM_START`，没有新波形、MAT 或辨识结果。完整原始日志为工作副本内 `wf1_refswitch_80us_20261016.log`，退出码 1。原始与工作副本 `FullBridge.slx` SHA-256 均为 `9D41F50FE30B8AF64603B765D4125F0B8A5B8AF5426018E862807F720EBB0D37`，说明本次内存改动没有写入 `.slx`。脚本已改为识别新块自动保留的物理连线，并逐端口断言 P/N/U/W 接线；在另行取得用户同意前不重跑。

## 2026-10-16 用户确认后单次修正重跑与边沿审计

- 用户明确同意修正已有物理连线后**重跑一次**。使用 `run_refswitch_once.m`，四个开关实例及门极驱动在两座全桥共用的 `FullBridge.slx` 副本中建立。MATLAB 显示八个功率端口均保留原连线，并逐一验证 `High1:P→U`、`High2:P→W`、`Low1:U→N`、`Low2:W→N`；随后保存工作副本。模型控制、理想变压器及负载未改，未添加三电容或新传感器。
- 单次 `sim('DualActiveBridgePlant_CurrentCnt','StopTime','8e-5')` 成功返回，MATLAB 退出码 0。`tout` 有 **19,685** 点，最大及中位时间间隔均为 **5 ns**；边沿附近求解器自动加密到小于 1 ns。完整原始日志为工作副本目录内 `wf1_refswitch_80us_retry_20261016.log`（45,039 字节，SHA-256 `CCFC1B531E38B04F5CCE3F8E0D1BD8041A80425F55094D48324B8714B79B6ED5`）；含 `SimulationOutput` 的 `wf1_refswitch_80us_20261016.mat` 为 55,583,499 字节，SHA-256 `7B819A89D854554B9C1C0B4F695330E023989967004F5A70D4E3DB68161DE128`。修改后的 `FullBridge.slx` 副本 SHA-256 为 `618ACA430988AD244E7124A3B13ABB7983B1A84087685B50E1FA986C49C32A1D`。原始源模型仍是上一节哈希，未覆盖。
- 只读脚本 `audit_saved_edges.m` 直接读取 MAT，不再运行仿真。`Vpinv` 范围约 −380.661～380.565 V，`Vsinv` 范围约 −300.641～300.633 V。忽略最初 5 µs，分别找到 11 次过零跃迁；采用标称桥端幅值的 `+80%→−80%` 或反向 `−80%→+80%` 阈值并作线性插值，得到相当于全摆幅的 10%–90% 时间：原边**中位 1.439304 ns**，范围 1.435555–1.439632 ns；副边**中位 1.253300 ns**，范围 1.250047–1.254895 ns。完整逐边沿数值在 `wf1_edge_metrics_20261016.log`。这一指标是模型输出，不是实测波形或器件数据表条件下的直接预测。
- 第一轮原模型桥端电压是数值瞬时跳变；本轮非理想器件确实把输出改为有限跃迁，但约 1.25–1.44 ns 明显快于先前研究设想的约 40 ns，也快于所引器件数据表在其指定测试条件下的典型纳秒级开关时间。**因此“模型可跑通”门槛通过，“可代表目标实际开关边沿”门槛未通过。**固定 `Ciss/Crss/Coss`、简化沟道转变、门极驱动及未建模封装/布局寄生均可能影响这一差异；本轮数据不能单独归因于其中任一项。下一次若追求物理保真，应先用同一器件/驱动条件下的实测或经验证开关双脉冲波形校准边沿，再决定是否接入三电容与端口双侧测量；不可仅把 1.4 ns 波形重新标成 40 ns。
- 本轮**没有** `Cp/Cs/Cps`、传感器带宽、夹具去嵌或 19 参数辨识，更没有实物验证或“自然 PWM 六维可辨”的结论。两侧桥端错时可从此 MAT 计算，但不等同于每个桥臂 20/30 ns 自然时差。
