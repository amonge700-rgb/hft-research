#ifndef DAB_CONFIG_H
#define DAB_CONFIG_H

/* Edit here only. Use a clean build. No live change. 1 = original SPS timing. */
#ifndef DAB_CASE_ID
#define DAB_CASE_ID 1
#endif
/* 0 = build blocked. 1 = separate logic board, power stages physically disconnected. */
#ifndef DAB_ISOLATED_LOGIC_ONLY
#define DAB_ISOLATED_LOGIC_ONLY 0
#endif
/* 1 requests the GPIO14 pulse. 0 = legacy control without the external pulse. */
#ifndef DAB_SYNC_ENABLE
#define DAB_SYNC_ENABLE 0
#endif
/* Set only after verifying the physical GPIO14 net, XBAR3 and isolation. */
#ifndef DAB_GPIO14_VERIFIED
#define DAB_GPIO14_VERIFIED 0
#endif

#if DAB_SYNC_ENABLE != 0 && DAB_SYNC_ENABLE != 1
#error "Bad sync option"
#endif
#if DAB_SYNC_ENABLE && DAB_GPIO14_VERIFIED != 1
#error "GPIO14 route must be verified on the actual board before a sync build"
#endif
#if !defined(CPU1) || defined(CPU2) || defined(_FLASH)
#error "This project supports CPU1 RAM only"
#endif

/* V1 profile numbers; angles below in 0.1 degree units.
 * 1: 01_mode/SPS_50k_36
 * 2: 01_mode/TPS_50k_center36
 * 3: 02_phase/SPS_50k_10
 * 4: 02_phase/SPS_50k_15
 * 5: 02_phase/SPS_50k_20
 * 6: 02_phase/SPS_50k_25
 * 7: 02_phase/SPS_50k_30
 * 8: 02_phase/SPS_50k_35
 * 9: 02_phase/SPS_50k_36
 * 10: 02_phase/SPS_50k_40
 * 11: 03_frequency/SPS_20k_36
 * 12: 03_frequency/SPS_50k_36
 * 13: 03_frequency/SPS_80k_36
 */
#if DAB_CASE_ID == 1
#define PWM_HZ   50000UL
#define AB_DEG10 360UL
#define P_DEG10  0UL
#define S_DEG10  0UL
#elif DAB_CASE_ID == 2
#define PWM_HZ   50000UL
#define AB_DEG10 315UL
#define P_DEG10  180UL
#define S_DEG10  270UL
#elif DAB_CASE_ID == 3
#define PWM_HZ   50000UL
#define AB_DEG10 100UL
#define P_DEG10  0UL
#define S_DEG10  0UL
#elif DAB_CASE_ID == 4
#define PWM_HZ   50000UL
#define AB_DEG10 150UL
#define P_DEG10  0UL
#define S_DEG10  0UL
#elif DAB_CASE_ID == 5
#define PWM_HZ   50000UL
#define AB_DEG10 200UL
#define P_DEG10  0UL
#define S_DEG10  0UL
#elif DAB_CASE_ID == 6
#define PWM_HZ   50000UL
#define AB_DEG10 250UL
#define P_DEG10  0UL
#define S_DEG10  0UL
#elif DAB_CASE_ID == 7
#define PWM_HZ   50000UL
#define AB_DEG10 300UL
#define P_DEG10  0UL
#define S_DEG10  0UL
#elif DAB_CASE_ID == 8
#define PWM_HZ   50000UL
#define AB_DEG10 350UL
#define P_DEG10  0UL
#define S_DEG10  0UL
#elif DAB_CASE_ID == 9
#define PWM_HZ   50000UL
#define AB_DEG10 360UL
#define P_DEG10  0UL
#define S_DEG10  0UL
#elif DAB_CASE_ID == 10
#define PWM_HZ   50000UL
#define AB_DEG10 400UL
#define P_DEG10  0UL
#define S_DEG10  0UL
#elif DAB_CASE_ID == 11
#define PWM_HZ   20000UL
#define AB_DEG10 360UL
#define P_DEG10  0UL
#define S_DEG10  0UL
#elif DAB_CASE_ID == 12
#define PWM_HZ   50000UL
#define AB_DEG10 360UL
#define P_DEG10  0UL
#define S_DEG10  0UL
#elif DAB_CASE_ID == 13
#define PWM_HZ   80000UL
#define AB_DEG10 360UL
#define P_DEG10  0UL
#define S_DEG10  0UL
#else
#error "Unknown DAB_CASE_ID"
#endif
#endif
