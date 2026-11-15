# LAB44 — published CM/DM capacitor topology and information-direction audit

Date: 2026-10-29. **No new DAB or COMSOL solve**. The script reads the saved H0–H3 normal-PWM waveforms and the already frozen H0 coefficients. Its purpose is to close the taskbook's published-topology baseline and small Fisher-direction check without changing the locked prediction protocol. Full machine-readable results: [audit_results.json](audit_results.json); code: [audit_baseline_information.py](audit_baseline_information.py).

## 1. A published capacitive topology is already the matched three-coordinate comparator

[Østergaard, Kjeldsen, and Nymand, IECON 2020, Fig. 4 and Eqs. (1), (2), (5)](https://findresearcher.sdu.dk/ws/portalfiles/portal/183171243/A_new_transformer_model_with_separate_common_mode_and_differential_mode_capacitance_IEEE_PDF_eXpress_approved_2.pdf) put `C1` across primary A–B, `C2` across secondary C–D, and `C12` between the midpoints of ideal equal half-windings. Therefore their three capacitor voltages are exactly `d_p=v_A−v_B`, `d_s=v_C−v_D`, and `c=(v_A+v_B−v_C−v_D)/2`. In our terminal notation, with `u=T v`, their **capacitive subnetwork** has

`W_sym = (C1 d_p² + C2 d_s² + C12 c²)/2`, hence `C_term,sym = Tᵀ diag(C1,C2,C12) T` and `i_C=s C_term,sym V`.

This is exactly the H0-fitted three-coordinate diagonal comparator already scored in LAB43. The audit checks all 16 terminal-matrix entries: maximum discrepancy **0 pF**. Its H0-fitted values are `C1=6.324500 pF`, `C2=3.262906 pF`, `C12=127.619418 pF`, all positive. Thus Figure C may legitimately call it an **Østergaard-type symmetric CM/DM capacitive-topology baseline**, not merely an arbitrary diagonal ablation. We are *not* claiming to have reproduced that paper's offline impedance extraction, its ideal transformer/magnetic path, or its original sample results. Both our predictors intentionally share the same numerical magnetic and physical-ground background so that the comparison isolates the capacitor representation.

The result is mixed in the predeclared 0.1–2.0 MHz band: H2 six/symmetric error is **6.25/6.67% primary** and **5.56/5.15% secondary**; H3 is **6.47/6.64% primary** and **5.66/5.32% secondary**. The six-coordinate model gains only 0.41 and 0.17 percentage points on the primary side, while the symmetric model gains 0.41 and 0.34 points on the secondary side. This is a fair topology comparison, not evidence of universal six-coordinate superiority. H1 is development evidence and appears in [Figure C](../LAB43_CM_POWER_CONDITION_20261028/figures/figure_C_model_ablation.pdf) with an asterisk.

## 2. The proposed Fisher-to-energy story is not supported by this check

For each saved condition, the code forms the four-current complex sensitivity `J=∂I/∂z` over h1–20, where all six entries of `z` are in pF. It computes `F=JᵀJ` for equal per-channel noise, with the known magnetic/ground background held fixed. The three energy-capacitance coordinates `Cx,Cd1,Cd2` are differentiated at the frozen H0 fit. Principal angles compare their local three-dimensional gradient rowspace with the top-three eigenspace of `F`; this is an information-direction diagnostic, not a parameter confidence interval. H1–H3 currents are **never used** in this calculation.

| Voltage condition | J condition number | Principal angles: energy 3-space vs F top 3 | Top-3 projection fractions for Cx, Cd1, Cd2 |
|---|---:|---|---|
| H0 | 245.61 | 0.59°, 29.09°, **89.05°** | **0.00027**, 0.775, 0.997 |
| H1 | 250.36 | 1.09°, 25.09°, **88.36°** | **0.00082**, 0.825, 0.995 |
| H2 | 241.68 | 0.28°, 32.88°, **89.67°** | **0.00003**, 0.724, 0.998 |
| H3 | 267.50 | 0.74°, 29.46°, **89.11°** | **0.00024**, 0.768, 0.996 |

The energy three-space includes an almost orthogonal direction relative to the highest-information three-space; `Cx` is especially weak in this fixed-background, equal-noise definition. Thus we **must not** write that Fisher's leading directions led to or justify the three chosen energy capacitors. Fisher still explains rank/conditioning and measurement configuration. An actual sensor-noise covariance and projection of uncertain magnetic/ground/gain nuisance directions were not supplied here; those could change the information ordering, but cannot be assumed to repair it. No additional large Fisher scan is authorized by this outcome.

## 3. Figure A and paper placement

The [editable Figure A](figures/figure_A_DAB_CM_DM_model.pdf) shows the four-terminal numerical measurement plane and the three-mode energy/current mapping. Its [contract](FIGURE_A_CONTRACT.md) and [QA](FIGURE_A_QA.md) keep the conceptual and measured claims distinct. Figure B/C from LAB43 were relabeled `Symmetric CM/DM (3)` after the exact topology mapping and remain unchanged numerically. The existing LaTeX draft was **not** edited; taskbook asked for results and a reconstruction proposal first.

## Stop point

The taskbook's minimal cross-condition experiment, one published capacitive-topology comparator, three primary figure assets, source audit, protocol, and small Fisher-direction check now exist. The strongest supported research claim is a frozen, normal-PWM, conditional two-side CM-current predictor on this one 56-turn numerical teacher over 0.1–2.0 MHz. To claim an experimentally deployable online estimator or a robust performance advantage of cross terms, a separate hardware/multi-device study is still required; these are beyond this taskbook's stated stopping point.
