# DAB PWM V2.1｜F28377D · CPU1_RAM · 双通道电压参考

**另一台电脑从这里开始。** 这是控制板逻辑验证用的 CCS 源工程，**未做 TI 目标编译、板上验收或带功率验证**。不要直接用于驱动功率级。暂不需要接 GPIO14、下载排线触发或另购同步模块。需要测量时先读 [A/B 采集表、触发与相位检查](MEASUREMENT.md)。

V2.1 沿用 V2 的 PWM 定时与 13 个编号（11 种时序），只把外部同步的默认请求改为关闭，更新自检和测量流程。不要把旧 V2 的同步设置与此版混用。**关闭外同步不等于关闭功率 PWM。**

## 获取与自检

只需本目录。若已下载单独 ZIP，解压后在包含 `check.py` 的目录运行自检；也可以用 Git 稀疏检出：

```powershell
git clone --filter=blob:none --sparse https://github.com/amonge700-rgb/hft-research.git hft-dab
cd hft-dab
git sparse-checkout set experiments/dab_pwm_ccs_v2
cd experiments/dab_pwm_ccs_v2
py -3 check.py
```

Python 3.9+，无需第三方包；有 Clang 可再运行 `py -3 check.py clang`。这是源码/模拟头检查，不会连接 USB 或启动 DSP。请在未改默认配置的干净副本运行；若换过 ID 或宏，自检可能按设计失败。没有 Python 也能在 CCS 导入。

给另一台电脑上的助手：先看本页和测量表，核对工具版本、项目链接并离线检查。默认阻断编译并非缺陷。不要自行放开保护、下载、烧写、启动硬件或上传数据。

## 1 · 在装了 CCS 的电脑上

1. 解压到全英文短路径，如 D:\DAB\V2。不要只复制 .c。选择 **File → Import Project(s)**（CCS 12 使用 Import CCS Projects），浏览到含 .project、.ccsproject、.cproject 的 **CCS** 子目录，导入 DAB_PWM_SYNC_V2。不要把原始 adc 示例或 V1 的 .c 再加进来。
2. 选 CPU1_RAM。原工程使用 C2000Ware 5.05.00.00、TI C2000 22.6.1.LTS、COFF、FPU32、XDS100v2。工程要依赖本机安装和 CCS 发现的 SDK、编译器及仿真器驱动，不随 ZIP 分发。检查 targetConfigs/TMS320F28377D.ccxml 与实际探头一致，设为当前目标。若工具不兼容，先在原 CCS 12.5 + 上述工具链复现，不能把 XDS100v2 随意换成不同型号。
3. 出现 F28x_Project.h 缺失或链接源带感叹号，先检查 CCS 的 C2000Ware 产品发现及 COM_TI_C2000WARE_INSTALL_DIR，它应指向含 device_support 的 SDK 根目录；10 个支持源来自 device_support/f2837xd 下的 common/source 和 headers/source，头文件与链接脚本来自相应 include 与 cmd。必要时在链接资源路径变量与构建变量中分别检查。无需旧电脑 D 盘路径。
4. **默认编译阻断是预期行为。** 只改 CCS/dab_config.h 各 #ifndef 下的 #define，不同时在 CCS 预定义重复赋值。头部四个选项如下。切换工况必须停机、保持功率级断开、重新干净编译，不支持在线热改。

| 选项 | 默认 | 含义 |
|---|---:|---|
| DAB_CASE_ID | 1 | 50 kHz SPS 36°，其他编号见下表 |
| DAB_ISOLATED_LOGIC_ONLY | 0 | 两侧母线物理断开、按实验室规程确认放电、驱动硬件禁止、独立控制板隔离逻辑验收时才设 1 |
| DAB_SYNC_ENABLE | 0 | 正常保持 0，不使用 GPIO14；内部 ePWM 同步不变 |
| DAB_GPIO14_VERIFIED | 0 | 确认实际 GPIO14 网络空闲、XBAR3 独占、接口及隔离条件后才设 1。未确认时不可启用同步 |

这些宏只防误编译，不能验证硬件。本次不启用外同步，不改 DAB_GPIO14_VERIFIED。仅在脱离功率级的独立控制板上做逻辑验收；默认编译遇到 Not for powered hardware 属于正常保护。

5. Clean → Build，确认日志编译 dab_main.c，生成新的 CPU1_RAM/DAB_PWM_SYNC_V2.out；检查 map 为 RAM 链接脚本 2837xD_RAM_lnk_cpu1.cmd，另有 F2837xD_Headers_nonBIOS_cpu1.cmd。**只在隔离的控制板上**执行 Test Connection、Debug Project，选择 C28xx_CPU1，检查停在 main 后再 Resume。不要连接功率级，不用旧 .out，不当作 Flash 工程。程序/调试器暂停不保证 PWM 引脚安全，复位也可能启动原 Flash 程序。
6. 在 Expressions 查看 dabCaseId、dabSyncStatus。每次检查前从控制板干净复位开始。重复下载若保留上一次 XBAR 占用会被拦截，**不删除检查、不强行解锁**。仅软件信息不能确认引脚、电气安全或实测波形。

## 2 · 状态及备用路由（本轮不接）

默认执行到初始化结束后应见 dabSyncStatus = 2，表示选择无外部同步，**不是故障**。不要求接任何触发排线。

仅供以后独立评估的路径：ePWM1 TBCTR=0 → EPWM1SYNCOUT → SYNCSELECT.SYNCOUT=0 → EXTSYNCOUT → OUTPUTXBAR3 的 MUX14=3 → GPIO14 功能 6（GMUX=1，MUX=2）。这是每个开关周期一次，不是系统时钟，也不是每两周期才触发的 ADC 中断。代码见 CCS/measurement_sync.h，在时基放行前检查和回读。GPIO6 仍是 ePWM4A，不能拿来直出 EXTSYNCOUT。

| dabSyncStatus | 意义 |
|---|---|
| 0 | 尚未完成；停在 main 时正常 |
| 1 | 仅表示路由寄存器回读通过，须另测脉冲 |
| 2 | 主动关闭外同步的对照模式 |
| 11 / 12 / 13 | GPIO14 不空闲或锁定 / OUTPUT3 已占用、反相、锁存或锁定 / 同步源或锁状态冲突 |
| 14 / 15 / 16 | 时基或主同步源异常 / XBAR 回读失败 / GPIO 复用回读失败 |

异常时 V2 不执行后续的 PWM 引脚切换和时基放行。这不是硬件关断机制。原程序的 InitSysCtrl、InitGpio 是全局初始化，本补丁不适合并入有其他任务正在驱动 IO 的运行系统。

## 3 · 验收范围

独立逻辑检查时，对照八路的首周期、稳态、极性、互补、无交叠、死区与移相；ePWM5/6 仍按原程序输出。100 MHz TBCLK 全周期死区计数下，50 个计数标称 500 ns。第一组 50 kHz SPS 36° 名义桥间延迟 2 µs；TPS 的理想零电平窗口每半周分别为 1、1.5 µs，不是等功率承诺。调制命令不是端口实测相位。

原软启动和 PI 调用禁用，未补齐过流、过压、故障联锁、Trip Zone、复位及停机安全策略。本程序不能替代实验室核准的带电控制程序。20 kHz 在同电压同占空下半周期伏秒是 50 kHz 的 2.5 倍，绝不能直接沿用先前母线工况。原 ADCA EOC2 中断读取 A/B SOC3 未证实就绪，不用于保护或测量同步。

## 4 · 版本表及复核

单位为寄存器计数、角度为理想差模脉冲中心差。TPS 外移 31.5°、两内偏移 18° 和 27°。各组的 SPS 50 kHz 36° 重复作为对照。

| ID | V1 名称 | TBPRD | CMPA | ADC CMPB | 从机 TBPHS 2/3/4 | 中心差 |
|---:|---|---:|---:|---:|---|---:|
| 1 | 01_mode/SPS_50k_36 | 1999 | 1000 | 1800 | 1000 / 800 / 800 | 36.00° |
| 2 | 01_mode/TPS_50k_center36 | 1999 | 1000 | 1800 | 900 / 825 / 675 | 36.00° |
| 3 | 02_phase/SPS_50k_10 | 1999 | 1000 | 1800 | 1000 / 944 / 944 | 10.08° |
| 4 | 02_phase/SPS_50k_15 | 1999 | 1000 | 1800 | 1000 / 917 / 917 | 14.94° |
| 5 | 02_phase/SPS_50k_20 | 1999 | 1000 | 1800 | 1000 / 889 / 889 | 19.98° |
| 6 | 02_phase/SPS_50k_25 | 1999 | 1000 | 1800 | 1000 / 861 / 861 | 25.02° |
| 7 | 02_phase/SPS_50k_30 | 1999 | 1000 | 1800 | 1000 / 833 / 833 | 30.06° |
| 8 | 02_phase/SPS_50k_35 | 1999 | 1000 | 1800 | 1000 / 806 / 806 | 34.92° |
| 9 | 02_phase/SPS_50k_36 | 1999 | 1000 | 1800 | 1000 / 800 / 800 | 36.00° |
| 10 | 02_phase/SPS_50k_40 | 1999 | 1000 | 1800 | 1000 / 778 / 778 | 39.96° |
| 11 | 03_frequency/SPS_20k_36 | 4999 | 2500 | 4500 | 2500 / 2000 / 2000 | 36.00° |
| 12 | 03_frequency/SPS_50k_36 | 1999 | 1000 | 1800 | 1000 / 800 / 800 | 36.00° |
| 13 | 03_frequency/SPS_80k_36 | 1249 | 625 | 1125 | 625 / 500 / 500 | 36.00° |

当前只做 XML、源文件、配置阻断、宏值、时序和宿主 Clang 的模拟头语法检查。复查：python check.py clang（也可指定 clang.exe 全路径；不传编译器则只做静态表格检查）。不验证芯片头的编译兼容性、链接地址或实际硬件。V1 保留不动。无实测数据。

资料：[TI F28377D 引脚及同步框图 pp.40,138](https://www.ti.com/lit/ds/symlink/tms320f28377d.pdf#page=138) · [TI XBAR MUX14](https://github.com/TexasInstruments/c2000ware-core-sdk/blob/main/driverlib/f2837xd/driverlib/xbar.h) · [GPIO 复用](https://github.com/TexasInstruments/c2000ware-core-sdk/blob/main/driverlib/f2837xd/driverlib/pin_map.h) · [Pico 安全说明](https://www.picotech.com/download/manuals/picoscope-usb-oscilloscope-quick-start-guide.pdf) · [TI 分阶段验证](https://www.ti.com/lit/ug/tidues0f/tidues0f.pdf#page=50) · [CCS 导入](https://software-dl.ti.com/ccs/esd/documents/users_guide_ccs_20.5.1/ccs_getting-started.html)。
