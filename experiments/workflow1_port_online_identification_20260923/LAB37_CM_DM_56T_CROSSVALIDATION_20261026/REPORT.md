# LAB37 — 56-turn closed-loop DAB cross-validation of the manuscript's CM/DM capacitance model

## Result

**The strict gate failed.** The saved LAB33 run has four terminal-voltage traces but only two positive-terminal current traces. With these two current channels, the six-column capacitance design has exact rank five, even though the interwinding mean-potential difference varies. The fitted six-coefficient model cannot uniquely recover the three derived energy coordinates. This does **not** falsify the manuscript's four-current numerical method; it means the currently logged DAB platform cannot validate that method as originally stated.

## Data and estimator boundary

No new COMSOL/Simulink run. Inputs are the LAB33 saved 80-us/5-ns 100-kHz DAB terminal waveforms, the lab 56-turn IW-only C matrix, and the 100-kHz R/L matrices. Input SHA-256 hashes are in `results.json`. The last 10-us cycle (2000 samples) is Fourier transformed. The same 5-ns backward-Euler frequency symbol as the forward simulation is used. Fit harmonics 1--20 (0.1--2 MHz); hold out 21--40 (2.1--4 MHz). The latter are different frequencies but belong to the *same cycle*, not an independent operating condition.

The estimator receives four terminal-voltage spectra, two measured current spectra, and the originating **oracle magnetic and ground matrices**. The magnetic network is reduced exactly under the saved discretization; the ground background is projected using H, so its high-frequency reduction is not exact. The estimator never receives internal currents or the reference six capacitance coefficients. Supplying the originating matrices is much stronger than a deployable online setting. Reference capacitances are defined by the manuscript's LF-inductive potential map H applied to the teacher's IW-only C matrix. They are model-defined, not externally measured truth.

## Why rank five is exact

Let `u = [dp, ds, c] = T vterm`, and `q = [-1/2, 1/2, 1]`. Then `q^T u = v(p-) - v(s-)`. A capacitance-energy perturbation `Delta M = gamma q q^T` becomes a branch between the two **unmeasured negative terminals**. It produces zero current at the two measured positive terminals for *every possible terminal voltage waveform*. Consequently more natural PWM harmonics, more bridge-leg skew, or a changed phase shift cannot recover this sixth direction without changing measurement channels or imposing a valid additional physical constraint. In the saved waveform, the h1--40 interwinding CM voltage-spectrum norm is 9.606 V; the failure is **not** simply constant CM voltage.

The two-current column-normalized singular values are 1.734, 1.374, 1.021, 0.248, 0.0472, and 1.99e-16. A **counterfactual** four-current design formed from the same recorded voltage (without inventing current measurements) has sixth singular value 0.03365. Thus the waveform has structural sixth-direction excitation for an appropriately instrumented setup, but the two measured currents cannot see it. These singular values are column-normalized structural diagnostics, not noise-weighted practical confidence bounds.

## Numeric scores

| Quantity | Projected reference | Fitted to two currents | Error |
|---|---:|---:|---:|
| Cx (pF) | 114.067 | 112.064 | 1.76% |
| Cd1 (pF) | 14.546 | 6.229 | 57.18% |
| Cd2 (pF) | 6.441 | 6.336 | 1.63% |

These numbers are for one least-norm solution of a rank-deficient fit. Null-direction shifts can change the three derived coordinates without changing either measured current, so the apparently small Cx/Cd2 errors are not proof of their unique recovery. The fitted M is still positive definite (smallest eigenvalue 3.554 pF), so a physicality gate alone would not reject this parameter error.

| Forward model | Fitted-band h1--20 total-current error | Held-out h21--40 total-current error | Held-out capacitive-increment error |
|---|---:|---:|---:|
| Full 56-turn BE replay | 0.246% | 1.565% | 1.795% |
| Projected-reference six-C model | 0.246% | 23.986% | 27.513% |
| Fitted six-C model | 0.244% | 19.525% | 22.396% |

The low-band *increment* metric has a 41.4% full-replay floor because the increment norm there is only 0.00548 A against a 0.922 A total-current norm; the 0.246% total-current match must therefore not be presented as capacitance recovery. The projected-reference model's 27.5% held-out increment error, far above the 1.8% full-network floor, also shows reduced-model/constant-H mismatch in this band. A fit to the **full-network replay instead of measured currents** still has 62.5% error in Cd1 and 24.8% held-out increment error versus recorded currents; hence the structural blind direction and model mismatch persist beyond waveform-export numerical error.

## Interpretation and next action

This is a negative cross-validation of the **currently available two-current interface**, not a negative result about the four-channel numerical estimator or a real device. Two conditions must be separated: (i) acquire the additional terminal-current information needed to remove the exact measurement null, and (ii) validate the reduced energy model over the chosen harmonic band. Both are necessary; the hypothetical full-rank voltage-only design does not prove either current-channel calibration or held-out predictive accuracy.

The smallest next experiment is to log the two missing terminal currents in a copy of the existing DAB model, without changing the transformer, control, or operating condition, then rerun the same predeclared split and scoring. This is a proposal, **not** performed in LAB37. Hardware measurements must later establish real terminal voltages, all current-channel timing/bandwidth, and an independent capacitance reference.

## Reproduction and outputs

- `run.py`: loads and hashes untouched source matrices/waveforms, performs the fixed projection, two-current fit, exact-null audit, and scoring.
- `results.json`, `harmonic_errors.csv`: full numeric output.
- `plot_validation.py`: publication figure from `results.json` only; vector PDF/SVG and 600-dpi PNG/TIFF. The scientific-figure static preflight passed 14/14 checks; the PNG was visually inspected at exported size.
