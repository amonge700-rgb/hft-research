# EXP-028 Physically directed mode definition and Fisher audit

## Question

Can the turn-level inverse problem be reduced to a small set of physically
interpretable coordinates before online identification, and which 3--5 of
those coordinates are independently observable from the present two-port data?

## Candidate physical modes

1. lower cross-winding capacitance region;
2. middle cross-winding capacitance region;
3. upper cross-winding capacitance region;
4. adjacent-turn capacitance within each winding;
5. turn-to-reference/core capacitance;
6. dominant PSD-preserving inductance mode;
7. second PSD-preserving inductance mode.

The capacitance updates preserve the Maxwell capacitance structure. The
inductance updates act on eigenvalues and therefore preserve symmetry and
positive definiteness.

## Selection logic

- marginal sensitivity measures whether a mode changes the observation;
- conditional Fisher information measures what remains after all other modes
  are allowed to compensate it;
- the mode-correlation matrix exposes confounding;
- exhaustive 3-, 4-, and 5-mode subset search maximizes the smallest singular
  value of the selected Jacobian.

The result is local to the current COMSOL geometry family, frequency set,
two-port observation, parameter scaling, and noise model. It must not be
described as a universal equivalent circuit.

## Run

```powershell
python -m pytest test_exp28.py
python run_exp28.py
```

## Outputs

- `results/mode_identifiability.csv`
- `results/mode_correlation.csv`
- `results/subset_audit.csv`
- `results/recommended_subsets.csv`
- `results/summary.json`
- `figures/exp28_physical_mode_fisher.png`

## First formal result (2026-09-21)

The audit used COMSOL teachers 8--11, the 13-frequency EXP-027 observation
band (20 kHz--10.02 MHz), and a 0.3% relative-noise scale.

- The two magnetic modes are the strongest and retain about 73% independent
  information after nuisance-mode compensation.
- `C_TC_reference` is the most separable capacitive coordinate. Its conditional
  Fisher information is 6.59, compared with 0.551 for `C_IT_adjacent`.
- The lower/middle/upper `C_WW` modes are almost collinear: their absolute
  pairwise correlations are 0.997--0.999 and their unique-information
  fractions are below 0.05%. The present two-port observation can therefore
  see an aggregate cross-winding-capacitance change but cannot reliably locate
  that change axially.
- The best E-optimal subsets are:
  - 3 modes: `C_TC_reference + L_mode_1 + L_mode_2`;
  - 4 modes: add `C_WW_lower` as a representative aggregate WW direction;
  - 5 modes: additionally add `C_IT_adjacent`.

The rising condition number (435, 1017, and 2197 for the best 3-, 4-, and
5-mode subsets) shows that adding physically named coordinates does not
guarantee independent observability. Spatial WW localization requires a new
measurement or boundary condition, such as common-mode/ground current, a third
terminal, a local tap voltage, or a deliberately asymmetric excitation.
