#ifndef MEASUREMENT_SYNC_H
#define MEASUREMENT_SYNC_H
/* Include after F28x_Project.h and dab_config.h in the single CPU1 main. */
volatile uint16_t dabCaseId = DAB_CASE_ID;
volatile uint16_t dabSyncStatus = 0U;

#if DAB_SYNC_ENABLE
/* Requires a clean reset, an unused OUTPUT3, and board-level pin approval.
 * Check before InitGpio() too: that library routine resets GPIO muxes. */
static uint16_t CheckSyncResources(void)
{
    if (GpioCtrlRegs.GPACSEL2.bit.GPIO14 != 0U ||
        (GpioCtrlRegs.GPALOCK.all & (1UL << 14)) != 0UL ||
        GpioCtrlRegs.GPAMUX1.bit.GPIO14 != 0U ||
        GpioCtrlRegs.GPAGMUX1.bit.GPIO14 != 0U ||
        GpioCtrlRegs.GPADIR.bit.GPIO14 != 0U ||
        GpioCtrlRegs.GPAODR.bit.GPIO14 != 0U)
        return 11U;
    if (OutputXbarRegs.OUTPUTLOCK.bit.LOCK != 0U ||
        OutputXbarRegs.OUTPUT3MUXENABLE.all != 0UL ||
        OutputXbarRegs.OUTPUTLATCHENABLE.bit.OUTPUT3 != 0U ||
        OutputXbarRegs.OUTPUTINV.bit.OUTPUT3 != 0U)
        return 12U;
    if (SyncSocRegs.SYNCSOCLOCK.bit.SYNCSELECT != 0U ||
        SyncSocRegs.SYNCSELECT.bit.SYNCOUT != 0U ||
        SyncSocRegs.SYNCSELECT.bit.EPWM4SYNCIN != 0U)
        return 13U;
    return 0U;
}

static uint16_t InitMeasurementSync(void)
{
    uint16_t rc = CheckSyncResources();
    if (rc != 0U) return rc;
    if (CpuSysRegs.PCLKCR0.bit.TBCLKSYNC != 0U ||
        EPwm1Regs.TBCTL.bit.SYNCOSEL != TB_CTR_ZERO ||
        EPwm1Regs.TBCTL.bit.PHSEN != TB_DISABLE)
        return 14U;

    /* EPWM1 ZRO -> EPWM1SYNCOUT -> EXTSYNCOUT -> OUTPUTXBAR3 */
    EALLOW;
    SyncSocRegs.SYNCSELECT.bit.SYNCOUT = 0U;
    OutputXbarRegs.OUTPUT3MUX0TO15CFG.bit.MUX14 = 3U;
    OutputXbarRegs.OUTPUT3MUXENABLE.bit.MUX14 = 1U;
    EDIS;
    if (SyncSocRegs.SYNCSELECT.bit.SYNCOUT != 0U ||
        OutputXbarRegs.OUTPUT3MUX0TO15CFG.bit.MUX14 != 3U ||
        OutputXbarRegs.OUTPUT3MUXENABLE.all != (1UL << 14))
        return 15U;

    /* GPIO14 function 6. Change GMUX only while MUX is zero. */
    EALLOW;
    GpioCtrlRegs.GPAMUX1.bit.GPIO14 = 0U;
    GpioCtrlRegs.GPAGMUX1.bit.GPIO14 = 1U;
    GpioCtrlRegs.GPAMUX1.bit.GPIO14 = 2U;
    EDIS;
    if (GpioCtrlRegs.GPAGMUX1.bit.GPIO14 != 1U ||
        GpioCtrlRegs.GPAMUX1.bit.GPIO14 != 2U)
        return 16U;
    return 1U; /* Register readback only; not evidence of an external pulse. */
}
#endif
#endif
