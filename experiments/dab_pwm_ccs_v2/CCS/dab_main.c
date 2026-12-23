//###########################################################################
//
// DAB PWM SYNC V2  |  F2837xD CPU1  |  ISOLATED LOGIC CHECK ONLY
// Fixed open-loop PWM. No automatic sweep. No added protection or soft start.
// Disconnect power stages and inhibit drivers externally before logic checks.
// One source per build. Never rely on debug halt to turn gate signals off.
//
#include "dab_config.h"
#if !defined(DAB_ISOLATED_LOGIC_ONLY) || DAB_ISOLATED_LOGIC_ONLY != 1
#error "Not for powered hardware. Isolated logic review build required."
#endif

#include "F28x_Project.h" // 包含寄存器定义的标准头文件
#include "math.h"
#include "measurement_sync.h"

//
// Defines
//
#define EPWM_FED        50      // 死区下降沿
#define EPWM_RED        50      // 死区上升沿
#define GPIO_LED        31
#define N               1000
#define ET_Count        2       // 2次事件触发一次ADC SOC
#define pi              3.1416

// Assumed TBCLK, not a command changing the PLL. All angle units = 0.1 deg.
// AB: delay of leg B1 wrt A1, not necessarily bridge pulse-center delay.
// P/S: departures from 180 deg leg separation; these are NOT dead times.
// Profile constants come from dab_config.h.
#define TICKS           (100000000UL / PWM_HZ)
#define FIXED_PERIOD    (TICKS - 1UL)
#define FIXED_CMP       (TICKS / 2UL)
#define ADC_CMPB        (TICKS * 9UL / 10UL)
#define Tc              ((float)ET_Count / (float)PWM_HZ)
#define TO_TICKS(x)     (((x) * TICKS + 1800UL) / 3600UL)
#define DLY_P           TO_TICKS(P_DEG10)
#define DLY_AB          TO_TICKS(AB_DEG10)
#define DLY_B2          TO_TICKS(AB_DEG10 + S_DEG10)
#define PHS_A2          (FIXED_CMP - DLY_P)
#define PHS_B1          (FIXED_CMP - DLY_AB)
#define PHS_B2          (FIXED_CMP - DLY_B2)
#if (PWM_HZ != 20000UL && PWM_HZ != 50000UL && PWM_HZ != 80000UL) || (TICKS % 2UL)
#error "Unsupported timebase"
#endif
#if (AB_DEG10 < 100UL || AB_DEG10 > 400UL) || (P_DEG10 > 0UL || S_DEG10 > 0UL) && (PWM_HZ != 50000UL || P_DEG10 != 180UL || S_DEG10 != 270UL || AB_DEG10 != 315UL)
#error "Outside reviewed timing set"
#endif
#if (PWM_HZ != 50000UL && AB_DEG10 != 360UL) || (ADC_CMPB >= FIXED_PERIOD) || (FIXED_CMP <= EPWM_RED + EPWM_FED) || (DLY_P >= FIXED_CMP || DLY_B2 >= FIXED_CMP)
#error "Invalid compare/phase timing or non-baseline frequency profile"
#endif

//
// Struct Definitions (保持不变)
//
typedef struct
{
    float now;
    float last;
    uint16_t value;
    float LP;
} Sample_Struct;

typedef struct
{
    uint16_t Freq;
    uint16_t Step;
    uint16_t CMP;
    uint16_t n;
    _Bool Finish;
} Start;

typedef struct
{
    float error;
    float given;
    float Kp;
    float Ki;
    float Fdb;
    float Up;
    float Ui;
    float Out;
    float OutMin;
    float OutMax;
    float ErrorMin;
    float ErrorMax;
} PI_Struct;

typedef struct
{
    float TBPHS_A1;
    float TBPHS_A2;
    float TBPHS_B1;
    float TBPHS_B2;
    float TBPHS_C1;
    float TBPHS_C2;
    float D_AB;
    float D_AC;
    float D_inner_1;
    float D_inner_2;
    float D_inner_3;
} MPS_Struct;

typedef struct
{
    float Vac;
    float V_alpha;
    float V_beta;
    float PD;
    float integral_2;
    float integral_3;
} SOGI_Struct;

typedef struct
{
    float u_alpha;
    float u_beta;
    float u_d;
    float u_q;
    float theta;
    float Kp;
    float Ki;
    float Up;
    float Ui;
    float omega;
} SPLL_Struct;

typedef struct
{
    float Vpp;
    float Given;
} OFFGRID;

//
// Function Prototypes
//
void InitADC_Regs(void);
void InitGPIO_Regs(void);
void InitEPWM_Regs(void);
void InitEPWM1_Regs(void);
void InitEPWM2_Regs(void);
void InitEPWM3_Regs(void);
void InitEPWM4_Regs(void);
void InitEPWM5_Regs(void);
void InitEPWM6_Regs(void);
void variable_init(void);
void PI_Calculate(PI_Struct *my_PI);

__interrupt void adcA1ISR(void);

//
// Global Variables
//
Start           Softstart;
Sample_Struct   Voltage_1;
Sample_Struct   Current_1;
// ... (保留其他未使用的变量定义以保持结构一致)
Sample_Struct   Voltage_2;
Sample_Struct   Voltage_3;
Sample_Struct   Voltage_4;
Sample_Struct   Current_2;
Sample_Struct   Current_3;
Sample_Struct   Current_4;
Sample_Struct   SMA_1;
Sample_Struct   SMA_2;
Sample_Struct   SMA_3;
Sample_Struct   SMA_4;

PI_Struct       PI_OutputVoltage_2;
PI_Struct       PI_OutputVoltage_3;
MPS_Struct      MPSVariable;
uint16_t        LED_Blink = 0;

//
// Main
//
void main(void)
{
    // 1. 系统初始化 (寄存器版标准流程)
    InitSysCtrl();
    DINT;
    EALLOW;
    CpuSysRegs.PCLKCR0.bit.TBCLKSYNC = 0;
    EDIS;
#if DAB_SYNC_ENABLE
    dabSyncStatus = CheckSyncResources();
    if (dabSyncStatus != 0U) { for (;;) { } }
#endif

    // 2. GPIO 初始化
    InitGpio(); // 将GPIO设为输入
    // Defer pin routing until the static setup has passed.

    // 3. 变量初始化
    variable_init();

    // 4. 中断初始化
    DINT;
    InitPieCtrl();
    IER = 0x0000;
    IFR = 0x0000;
    InitPieVectTable();

    // 注册 ISR
    EALLOW;
    PieVectTable.ADCA1_INT = &adcA1ISR;
    EDIS;

    // 5. 外设初始化 (寄存器操作)
    EALLOW;
    CpuSysRegs.PCLKCR0.bit.TBCLKSYNC = 0; // 先关闭PWM时钟
    EDIS;

    InitADC_Regs();
    InitEPWM_Regs();  // 配置全局PWM设置(如SOC触发)
    InitEPWM1_Regs();
    InitEPWM2_Regs();
    InitEPWM3_Regs();
    InitEPWM4_Regs();
    InitEPWM5_Regs();
    InitEPWM6_Regs();

#if DAB_SYNC_ENABLE
    dabSyncStatus = InitMeasurementSync();
    if (dabSyncStatus != 1U) { for (;;) { } } /* No TBCLKSYNC release */
#else
    dabSyncStatus = 2U; /* no external sync requested */
#endif
    InitGPIO_Regs();

    EALLOW;
    CpuSysRegs.PCLKCR0.bit.TBCLKSYNC = 1; // 开启PWM时钟
    EDIS;

    // 6. 使能中断
    IER |= M_INT1; // Enable Group 1 (ADCA1 is in Group 1)
    PieCtrlRegs.PIEIER1.bit.INTx1 = 1; // Enable ADCA1 INT

    EINT;
    ERTM;

    while(1)
    {
        // Idle loop
    }
}

//
// Variable Init
//
void variable_init(void)
{
    // --- 软启动逻辑已禁用，直接给稳态值 ---
    Softstart.Freq = FIXED_PERIOD;
    Softstart.CMP = FIXED_CMP;
    Softstart.Step = 2;
    Softstart.n = 0;
    Softstart.Finish = 1; // 强制标记为完成

    Voltage_1.now = 0;
    Voltage_1.last = 0;
    Voltage_1.value = 0;
    Voltage_1.LP = 0.2;

    Voltage_2.now = 0;
    Voltage_2.last = 0;
    Voltage_2.value = 0;
    Voltage_2.LP = 0.2;

    Voltage_3.now = 0;
    Voltage_3.last = 0;
    Voltage_3.value = 0;
    Voltage_3.LP = 0.2;

    PI_OutputVoltage_2.Ki = 5;
    PI_OutputVoltage_2.Kp = 0.01;
    PI_OutputVoltage_2.Ui = 0;
    PI_OutputVoltage_2.given = 100;
    PI_OutputVoltage_2.OutMax = 0.45; // 限制最大移相占空比
    PI_OutputVoltage_2.OutMin = -0.45;
    PI_OutputVoltage_2.error = 0;
    PI_OutputVoltage_2.ErrorMax = 5;
    PI_OutputVoltage_2.ErrorMin = -5;

    PI_OutputVoltage_3.Ki = 5;
    PI_OutputVoltage_3.Kp = 0.01;
    PI_OutputVoltage_3.Ui = 0;
    PI_OutputVoltage_3.given = 100;
    PI_OutputVoltage_3.OutMax = 0.45; // 限制最大移相占空比
    PI_OutputVoltage_3.OutMin = -0.45;
    PI_OutputVoltage_3.error = 0;
    PI_OutputVoltage_3.ErrorMax = 5;
    PI_OutputVoltage_3.ErrorMin = -5;

    // Diagnostic mirrors only. No live phase control in the ISR.
    MPSVariable.D_AB = (float)AB_DEG10 / 1800.0f;
    MPSVariable.D_AC = 0;
    MPSVariable.D_inner_1 = (float)P_DEG10 / 1800.0f;
    MPSVariable.D_inner_2 = (float)S_DEG10 / 1800.0f;
    MPSVariable.D_inner_3 = 0;
    MPSVariable.TBPHS_A1 = 0;
    MPSVariable.TBPHS_A2 = PHS_A2;
    MPSVariable.TBPHS_B1 = PHS_B1;
    MPSVariable.TBPHS_B2 = PHS_B2;
    MPSVariable.TBPHS_C1 = FIXED_CMP;
    MPSVariable.TBPHS_C2 = FIXED_CMP;
}

//
// GPIO Configuration (Register Level)
//
void InitGPIO_Regs()
{
    EALLOW;
    // LED (GPIO 31)
    GpioCtrlRegs.GPAMUX2.bit.GPIO31 = 0; // GPIO
    GpioCtrlRegs.GPADIR.bit.GPIO31 = 1;  // Output

    // PWM PinMux (GPIO 0-11 -> EPWM1-6 A/B)
    GpioCtrlRegs.GPAMUX1.bit.GPIO0 = 1;  // 01 = EPWM1A
    GpioCtrlRegs.GPAMUX1.bit.GPIO1 = 1;  // 01 = EPWM1B
    GpioCtrlRegs.GPAMUX1.bit.GPIO2 = 1;  // EPWM2A
    GpioCtrlRegs.GPAMUX1.bit.GPIO3 = 1;  // EPWM2B
    GpioCtrlRegs.GPAMUX1.bit.GPIO4 = 1;  // EPWM3A
    GpioCtrlRegs.GPAMUX1.bit.GPIO5 = 1;  // EPWM3B
    GpioCtrlRegs.GPAMUX1.bit.GPIO6 = 1;  // EPWM4A
    GpioCtrlRegs.GPAMUX1.bit.GPIO7 = 1;  // EPWM4B
    GpioCtrlRegs.GPAMUX1.bit.GPIO8 = 1;  // EPWM5A
    GpioCtrlRegs.GPAMUX1.bit.GPIO9 = 1;  // EPWM5B
    GpioCtrlRegs.GPAMUX1.bit.GPIO10 = 1; // EPWM6A
    GpioCtrlRegs.GPAMUX1.bit.GPIO11 = 1; // EPWM6B
    EDIS;
}

//
// ADC Configuration (Register Level)
//
void InitADC_Regs(void)
{
    EALLOW;
    // 1. ADC Clock
    AdcaRegs.ADCCTL2.bit.PRESCALE = 6; // /4.0
    AdcbRegs.ADCCTL2.bit.PRESCALE = 6;
    AdccRegs.ADCCTL2.bit.PRESCALE = 6;

    // 2. Mode (12-bit, Single Ended)
    AdcaRegs.ADCCTL2.bit.RESOLUTION = 0; // 12-bit
    AdcaRegs.ADCCTL2.bit.SIGNALMODE = 0; // Single-ended

    AdcbRegs.ADCCTL2.bit.RESOLUTION = 0;
    AdcbRegs.ADCCTL2.bit.SIGNALMODE = 0;

    AdccRegs.ADCCTL2.bit.RESOLUTION = 0;
    AdccRegs.ADCCTL2.bit.SIGNALMODE = 0;

    // 3. Power Up & Pulse Mode
    AdcaRegs.ADCCTL1.bit.INTPULSEPOS = 1; // End of conversion
    AdcaRegs.ADCCTL1.bit.ADCPWDNZ = 1;    // Power up

    AdcbRegs.ADCCTL1.bit.INTPULSEPOS = 1;
    AdcbRegs.ADCCTL1.bit.ADCPWDNZ = 1;

    AdccRegs.ADCCTL1.bit.INTPULSEPOS = 1;
    AdccRegs.ADCCTL1.bit.ADCPWDNZ = 1;

    DELAY_US(1000); // Wait for power up

    // 4. SOC Configuration
    // ACQPS = 14 (75ns) for 12-bit
    // Trigger = EPWM1SOCA (0x05)

    // ADCA SOC0-5
    AdcaRegs.ADCSOC0CTL.bit.CHSEL = 0;  // ADCIN0
    AdcaRegs.ADCSOC0CTL.bit.TRIGSEL = 5; // EPWM1SOCA
    AdcaRegs.ADCSOC0CTL.bit.ACQPS = 14;

    AdcaRegs.ADCSOC1CTL.bit.CHSEL = 1;  // ADCIN1
    AdcaRegs.ADCSOC1CTL.bit.TRIGSEL = 5;
    AdcaRegs.ADCSOC1CTL.bit.ACQPS = 14;

    AdcaRegs.ADCSOC2CTL.bit.CHSEL = 2;  // ADCIN2 (Voltage_2)
    AdcaRegs.ADCSOC2CTL.bit.TRIGSEL = 5;
    AdcaRegs.ADCSOC2CTL.bit.ACQPS = 14;

    AdcaRegs.ADCSOC3CTL.bit.CHSEL = 3;  // ADCIN3 (Voltage_1)
    AdcaRegs.ADCSOC3CTL.bit.TRIGSEL = 5;
    AdcaRegs.ADCSOC3CTL.bit.ACQPS = 14;

    AdcaRegs.ADCSOC4CTL.bit.CHSEL = 4;  // ADCIN4
    AdcaRegs.ADCSOC4CTL.bit.TRIGSEL = 5;
    AdcaRegs.ADCSOC4CTL.bit.ACQPS = 14;

    AdcaRegs.ADCSOC5CTL.bit.CHSEL = 5;  // ADCIN5
    AdcaRegs.ADCSOC5CTL.bit.TRIGSEL = 5;
    AdcaRegs.ADCSOC5CTL.bit.ACQPS = 14;

    // ADCB SOC0-3 (SMA_1 is SOC3)
    AdcbRegs.ADCSOC0CTL.bit.CHSEL = 0;
    AdcbRegs.ADCSOC0CTL.bit.TRIGSEL = 5;
    AdcbRegs.ADCSOC0CTL.bit.ACQPS = 14;

    AdcbRegs.ADCSOC1CTL.bit.CHSEL = 1;
    AdcbRegs.ADCSOC1CTL.bit.TRIGSEL = 5;
    AdcbRegs.ADCSOC1CTL.bit.ACQPS = 14;

    AdcbRegs.ADCSOC2CTL.bit.CHSEL = 2;
    AdcbRegs.ADCSOC2CTL.bit.TRIGSEL = 5;
    AdcbRegs.ADCSOC2CTL.bit.ACQPS = 14;

    AdcbRegs.ADCSOC3CTL.bit.CHSEL = 3;  // SMA_1
    AdcbRegs.ADCSOC3CTL.bit.TRIGSEL = 5;
    AdcbRegs.ADCSOC3CTL.bit.ACQPS = 14;

    // ADCC SOC2-3
    AdccRegs.ADCSOC2CTL.bit.CHSEL = 2;
    AdccRegs.ADCSOC2CTL.bit.TRIGSEL = 5;
    AdccRegs.ADCSOC2CTL.bit.ACQPS = 14;

    AdccRegs.ADCSOC3CTL.bit.CHSEL = 3;
    AdccRegs.ADCSOC3CTL.bit.TRIGSEL = 5;
    AdccRegs.ADCSOC3CTL.bit.ACQPS = 14;

    // 5. Interrupt Setup
    AdcaRegs.ADCINTSEL1N2.bit.INT1SEL = 2; // End of SOC2 triggers INT1
    AdcaRegs.ADCINTSEL1N2.bit.INT1E = 1;   // Enable INT1
    AdcaRegs.ADCINTFLGCLR.bit.ADCINT1 = 1; // Clear flag
    EDIS;
}

//
// Global EPWM Trigger Config
//
void InitEPWM_Regs(void)
{
    EALLOW;
    // EPWM1 SOCA configuration
    // Trigger source: CMPB incrementing (TBCTR = CMPB & UP count)
    EPwm1Regs.ETSEL.bit.SOCASEL = 6;

    // Trigger Enable
    EPwm1Regs.ETSEL.bit.SOCAEN = 1;

    // Event Prescale: 2nd event triggers SOC (ET_Count)
    EPwm1Regs.ETPS.bit.SOCAPRD = ET_Count;
    EDIS;
}

//
// EPWM1 Init (Master)
//
void InitEPWM1_Regs(void)
{
    EALLOW;
    // Time Base
    EPwm1Regs.TBPRD = FIXED_PERIOD;
    EPwm1Regs.TBPHS.bit.TBPHS = 0;
    EPwm1Regs.TBCTR = 0;

    EPwm1Regs.TBCTL.bit.CTRMODE = TB_COUNT_UP; // Up Count
    EPwm1Regs.TBCTL.bit.PHSEN = TB_DISABLE;    // Master disables loading
    EPwm1Regs.TBCTL.bit.HSPCLKDIV = TB_DIV1;
    EPwm1Regs.TBCTL.bit.CLKDIV = TB_DIV1;
    EPwm1Regs.TBCTL.bit.SYNCOSEL = TB_CTR_ZERO; // Output Sync on Zero

    // Counter Compare (Shadow enabled)
    EPwm1Regs.CMPCTL.bit.SHDWAMODE = CC_SHADOW;
    EPwm1Regs.CMPCTL.bit.SHDWBMODE = CC_SHADOW;
    EPwm1Regs.CMPCTL.bit.LOADAMODE = CC_CTR_ZERO;
    EPwm1Regs.CMPCTL.bit.LOADBMODE = CC_CTR_ZERO;

    EPwm1Regs.CMPA.bit.CMPA = FIXED_CMP;
    EPwm1Regs.CMPB.bit.CMPB = ADC_CMPB; // 90% of period

    // Action Qualifier
    EPwm1Regs.AQCTLA.bit.ZRO = AQ_CLEAR;
    EPwm1Regs.AQCTLA.bit.CAU = AQ_SET; // Set on CMPA Up
    EPwm1Regs.AQCTLB.bit.ZRO = AQ_SET;   // Set on Zero
    EPwm1Regs.AQCTLB.bit.CAU = AQ_CLEAR; // Clear on CMPA Up


    // Dead Band
    EPwm1Regs.DBCTL.bit.IN_MODE = DBA_ALL;
    EPwm1Regs.DBCTL.bit.POLSEL = DB_ACTV_HIC; // Active High Complementary
    EPwm1Regs.DBCTL.bit.OUT_MODE = DB_FULL_ENABLE;
    EPwm1Regs.DBRED.bit.DBRED = EPWM_RED;
    EPwm1Regs.DBFED.bit.DBFED = EPWM_FED;
    EDIS;
}

//
// EPWM2 Init (Slave) - Other slaves are similar
//
void InitEPWM2_Regs(void)
{
    EALLOW;
    EPwm2Regs.TBPRD = FIXED_PERIOD;
    EPwm2Regs.TBPHS.bit.TBPHS = PHS_A2;
    EPwm2Regs.TBCTR = 0;

    EPwm2Regs.TBCTL.bit.CTRMODE = TB_COUNT_UP;
    EPwm2Regs.TBCTL.bit.PHSEN = TB_ENABLE;     // Slave enables loading
    EPwm2Regs.TBCTL.bit.HSPCLKDIV = TB_DIV1;
    EPwm2Regs.TBCTL.bit.CLKDIV = TB_DIV1;
    EPwm2Regs.TBCTL.bit.SYNCOSEL = TB_SYNC_IN; // Pass through Sync

    // Shadow Loading for Phase Shift (Critical for control)
    // Note: On F2837x, TBPHS is loaded on SYNCIN if PHSEN=1.
    // Ensure registers are shadowed.
    EPwm2Regs.CMPCTL.bit.SHDWAMODE = CC_SHADOW;
    EPwm2Regs.CMPCTL.bit.SHDWBMODE = CC_SHADOW;
    EPwm2Regs.CMPCTL.bit.LOADAMODE = CC_CTR_ZERO;
    EPwm2Regs.CMPCTL.bit.LOADBMODE = CC_CTR_ZERO;

    EPwm2Regs.CMPA.bit.CMPA = FIXED_CMP;
    EPwm2Regs.CMPB.bit.CMPB = FIXED_CMP;

    // Action Qualifier (Same as Master for output behavior)
    EPwm2Regs.AQCTLA.bit.ZRO = AQ_CLEAR;
    EPwm2Regs.AQCTLA.bit.CAU = AQ_SET;
    EPwm2Regs.AQCTLB.bit.ZRO = AQ_SET;
    EPwm2Regs.AQCTLB.bit.CAU = AQ_CLEAR;

    // Dead Band
    EPwm2Regs.DBCTL.bit.IN_MODE = DBA_ALL;
    EPwm2Regs.DBCTL.bit.POLSEL = DB_ACTV_HIC;
    EPwm2Regs.DBCTL.bit.OUT_MODE = DB_FULL_ENABLE;
    EPwm2Regs.DBRED.bit.DBRED = EPWM_RED;
    EPwm2Regs.DBFED.bit.DBFED = EPWM_FED;
    EDIS;
}

void InitEPWM3_Regs(void) { /* Similar to EPWM2, replace 2 with 3 */
    EALLOW;
    EPwm3Regs.TBPRD = FIXED_PERIOD;
    EPwm3Regs.TBPHS.bit.TBPHS = PHS_B1;
    EPwm3Regs.TBCTR = 0;
    EPwm3Regs.TBCTL.bit.CTRMODE = TB_COUNT_UP;
    EPwm3Regs.TBCTL.bit.PHSEN = TB_ENABLE;
    EPwm3Regs.TBCTL.bit.HSPCLKDIV = TB_DIV1;
    EPwm3Regs.TBCTL.bit.CLKDIV = TB_DIV1;
    EPwm3Regs.TBCTL.bit.SYNCOSEL = TB_SYNC_IN;
    EPwm3Regs.CMPCTL.bit.SHDWAMODE = CC_SHADOW;
    EPwm3Regs.CMPCTL.bit.LOADAMODE = CC_CTR_ZERO;
    EPwm3Regs.CMPA.bit.CMPA = FIXED_CMP;
    EPwm3Regs.AQCTLA.bit.ZRO = AQ_SET;
    EPwm3Regs.AQCTLA.bit.CAU = AQ_CLEAR;
    EPwm3Regs.AQCTLB.bit.CAU = AQ_CLEAR;
    EPwm3Regs.AQCTLB.bit.ZRO = AQ_SET;
    EPwm3Regs.DBCTL.bit.IN_MODE = DBA_ALL;
    EPwm3Regs.DBCTL.bit.POLSEL = DB_ACTV_HIC;
    EPwm3Regs.DBCTL.bit.OUT_MODE = DB_FULL_ENABLE;
    EPwm3Regs.DBRED.bit.DBRED = EPWM_RED;
    EPwm3Regs.DBFED.bit.DBFED = EPWM_FED;
    EDIS;
}
void InitEPWM4_Regs(void) { /* Similar to EPWM2, replace 2 with 4 */
    EALLOW;
    EPwm4Regs.TBPRD = FIXED_PERIOD;
    EPwm4Regs.TBPHS.bit.TBPHS = PHS_B2;
    EPwm4Regs.TBCTR = 0;
    EPwm4Regs.TBCTL.bit.CTRMODE = TB_COUNT_UP;
    EPwm4Regs.TBCTL.bit.PHSEN = TB_ENABLE;
    EPwm4Regs.TBCTL.bit.HSPCLKDIV = TB_DIV1;
    EPwm4Regs.TBCTL.bit.CLKDIV = TB_DIV1;
    EPwm4Regs.TBCTL.bit.SYNCOSEL = TB_SYNC_IN;
    EPwm4Regs.CMPCTL.bit.SHDWAMODE = CC_SHADOW;
    EPwm4Regs.CMPCTL.bit.LOADAMODE = CC_CTR_ZERO;
    EPwm4Regs.CMPA.bit.CMPA = FIXED_CMP;
    EPwm4Regs.AQCTLA.bit.ZRO = AQ_CLEAR;
    EPwm4Regs.AQCTLA.bit.CAU = AQ_SET;
    EPwm4Regs.AQCTLB.bit.ZRO = AQ_SET;
    EPwm4Regs.AQCTLB.bit.CAU = AQ_CLEAR;
    EPwm4Regs.DBCTL.bit.IN_MODE = DBA_ALL;
    EPwm4Regs.DBCTL.bit.POLSEL = DB_ACTV_HIC;
    EPwm4Regs.DBCTL.bit.OUT_MODE = DB_FULL_ENABLE;
    EPwm4Regs.DBRED.bit.DBRED = EPWM_RED;
    EPwm4Regs.DBFED.bit.DBFED = EPWM_FED;
    EDIS;
}
void InitEPWM5_Regs(void) { /* Similar to EPWM2, replace 2 with 5 */
    EALLOW;
    EPwm5Regs.TBPRD = FIXED_PERIOD;
    EPwm5Regs.TBPHS.bit.TBPHS = FIXED_CMP;
    EPwm5Regs.TBCTR = 0;
    EPwm5Regs.TBCTL.bit.CTRMODE = TB_COUNT_UP;
    EPwm5Regs.TBCTL.bit.PHSEN = TB_ENABLE;
    EPwm5Regs.TBCTL.bit.HSPCLKDIV = TB_DIV1;
    EPwm5Regs.TBCTL.bit.CLKDIV = TB_DIV1;
    EPwm5Regs.TBCTL.bit.SYNCOSEL = TB_SYNC_IN;
    EPwm5Regs.CMPCTL.bit.SHDWAMODE = CC_SHADOW;
    EPwm5Regs.CMPCTL.bit.LOADAMODE = CC_CTR_ZERO;
    EPwm5Regs.CMPA.bit.CMPA = FIXED_CMP;
    EPwm5Regs.AQCTLA.bit.ZRO = AQ_SET;
    EPwm5Regs.AQCTLA.bit.CAU = AQ_CLEAR;
    EPwm5Regs.AQCTLB.bit.CAU = AQ_CLEAR;
    EPwm5Regs.AQCTLB.bit.ZRO = AQ_SET;
    EPwm5Regs.DBCTL.bit.IN_MODE = DBA_ALL;
    EPwm5Regs.DBCTL.bit.POLSEL = DB_ACTV_HIC;
    EPwm5Regs.DBCTL.bit.OUT_MODE = DB_FULL_ENABLE;
    EPwm5Regs.DBRED.bit.DBRED = EPWM_RED;
    EPwm5Regs.DBFED.bit.DBFED = EPWM_FED;
    EDIS;
}
void InitEPWM6_Regs(void) { /* Similar to EPWM2, replace 2 with 6 */
    EALLOW;
    EPwm6Regs.TBPRD = FIXED_PERIOD;
    EPwm6Regs.TBPHS.bit.TBPHS = FIXED_CMP;
    EPwm6Regs.TBCTR = 0;
    EPwm6Regs.TBCTL.bit.CTRMODE = TB_COUNT_UP;
    EPwm6Regs.TBCTL.bit.PHSEN = TB_ENABLE;
    EPwm6Regs.TBCTL.bit.HSPCLKDIV = TB_DIV1;
    EPwm6Regs.TBCTL.bit.CLKDIV = TB_DIV1;
    EPwm6Regs.TBCTL.bit.SYNCOSEL = TB_SYNC_IN;
    EPwm6Regs.CMPCTL.bit.SHDWAMODE = CC_SHADOW;
    EPwm6Regs.CMPCTL.bit.LOADAMODE = CC_CTR_ZERO;
    EPwm6Regs.CMPA.bit.CMPA = FIXED_CMP;
    EPwm6Regs.AQCTLA.bit.ZRO = AQ_CLEAR;
    EPwm6Regs.AQCTLA.bit.CAU = AQ_SET;
    EPwm6Regs.AQCTLB.bit.ZRO = AQ_SET;
    EPwm6Regs.AQCTLB.bit.CAU = AQ_CLEAR;
    EPwm6Regs.DBCTL.bit.IN_MODE = DBA_ALL;
    EPwm6Regs.DBCTL.bit.POLSEL = DB_ACTV_HIC;
    EPwm6Regs.DBCTL.bit.OUT_MODE = DB_FULL_ENABLE;
    EPwm6Regs.DBRED.bit.DBRED = EPWM_RED;
    EPwm6Regs.DBFED.bit.DBFED = EPWM_FED;
    EDIS;
}

//
// PI Controller
//
void PI_Calculate(PI_Struct *my_PI)
{
    my_PI->error = my_PI->given - my_PI->Fdb;
    if(my_PI->error > my_PI->ErrorMax) my_PI->error = my_PI->ErrorMax;
    else if(my_PI->error < my_PI->ErrorMin) my_PI->error = my_PI->ErrorMin;

    my_PI->Up = my_PI->Kp * my_PI->error;
    my_PI->Ui = my_PI->Ui + my_PI->Ki * Tc * my_PI->error;

    if(my_PI->Ui >= my_PI->OutMax) my_PI->Ui = my_PI->OutMax;
    else if(my_PI->Ui <= my_PI->OutMin) my_PI->Ui = my_PI->OutMin;

    my_PI->Out = my_PI->Up + my_PI->Ui;

    if(my_PI->Out >= my_PI->OutMax) my_PI->Out = my_PI->OutMax;
    else if(my_PI->Out <= my_PI->OutMin) my_PI->Out = my_PI->OutMin;
}

//
// ISR
//
__interrupt void adcA1ISR(void)
{
    // 1. Read ADC
    Voltage_1.value = AdcaResultRegs.ADCRESULT3; // Read SOC3
    Voltage_1.now = 0.1018 * Voltage_1.value;
    Voltage_1.now = Voltage_1.LP * Voltage_1.now + (1.0 - Voltage_1.LP) * Voltage_1.last;
    Voltage_1.last = Voltage_1.now;

    Voltage_2.value = AdcaResultRegs.ADCRESULT2; // Read SOC2
    Voltage_2.now = 0.1006 * Voltage_2.value;
    Voltage_2.now = Voltage_2.LP * Voltage_2.now + (1.0 - Voltage_2.LP) * Voltage_2.last;
    Voltage_2.last = Voltage_2.now;

    Voltage_3.value = AdcaResultRegs.ADCRESULT1; // Read SOC2
    Voltage_3.now = 0.1015 * Voltage_3.value+1;
    Voltage_3.now = Voltage_3.LP * Voltage_3.now + (1.0 - Voltage_3.LP) * Voltage_3.last;
    Voltage_3.last = Voltage_3.now;

    SMA_1.value = AdcbResultRegs.ADCRESULT3;     // Read SOC3
    SMA_1.now = 0.2005 * SMA_1.value - 273.7;
    SMA_1.now = SMA_1.LP * SMA_1.now + (1.0 - SMA_1.LP) * SMA_1.last;
    SMA_1.last = SMA_1.now;

    // Constant TBPHS values preloaded before TBCLKSYNC. No ISR writes.
    // Original soft start and closed-loop calls remain disabled.

    // 5. LED Blink
    LED_Blink++;
    if(LED_Blink > 2000)
    {
        GpioDataRegs.GPATOGGLE.bit.GPIO31 = 1; // Toggle LED
        LED_Blink = 0;
    }

    // 6. Clear Interrupt Flags
    AdcaRegs.ADCINTFLGCLR.bit.ADCINT1 = 1; // Clear ADC INT1 flag
    if(AdcaRegs.ADCINTOVF.bit.ADCINT1 == 1)
    {
        AdcaRegs.ADCINTOVFCLR.bit.ADCINT1 = 1; // Clear Overflow
    }

    PieCtrlRegs.PIEACK.all = PIEACK_GROUP1; // Acknowledge PIE Group 1
}
