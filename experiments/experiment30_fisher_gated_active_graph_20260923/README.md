# EXP-030: Fisher-gated active graph-mode identification

## Pre-registered question

Can at most two realizable auxiliary channels make the three axial
cross-winding-capacitance (`C_WW`) modes practically identifiable, and can a
Fisher gate prevent false internal updates when the information remains
insufficient?

This experiment does **not** attempt to recover all turn-to-turn edges.

## Fixed protocol

- Physical coordinates: the seven EXP-028 modes.
- Design geometries: COMSOL teachers 0--9. Teachers 10--11 are held out until
  nonlinear validation.
- Base observation: complete two-port admittance over the EXP-028 frequency set.
- Candidate channels: six high-impedance turn taps and primary/secondary
  ground-displacement-current channels.
- Budget: at most two auxiliary channels and total cost no greater than 2.2.
- Objective: maximize the worst-design-geometry conditional `C_WW` Fisher
  minimum eigenvalue after nuisance-mode compensation.
- Sensor model: channel-specific noise, finite bandwidth, and capacitive tap
  loading. The nominal response magnitude normalization and noise whitening are
  separate operations.
- Practical Fisher gate: all three conditional `C_WW` eigenvalues must be at
  least 100, corresponding to a local CRLB standard deviation no greater than
  0.1 log-parameter units.
- Nonlinear validation: noisy Monte Carlo on held-out teachers 10--11, reporting
  parameter error, boundary hits, update rejection, response error, internal
  voltage error, and cross-winding displacement-current error.

## Methods compared

1. nominal/no update;
2. multi-start nonlinear physics inversion;
3. Fisher-gated physics inversion (weak conditional `C_WW` directions are
   rejected rather than freely fitted);
4. optional graph-network initialization followed by the same physical
   correction and Fisher gate.

The graph network is not allowed to create information: its update is projected
onto locally supported directions and is judged by internal-coordinate and
internal-task errors, not port fit alone.

## Run

```powershell
python -m pytest test_exp30.py
python run_exp30.py --cases 40 --seeds 3
```

Use `--quick` for a smoke run. The first formal run deliberately executes the
physics and gate baselines before enabling the optional learned initializer.

## First formal result (2026-09-23)

The robust OED audit compared 37 feasible designs. `tap_P2 + tap_P4` maximized
the worst-design-geometry conditional `C_WW` minimum eigenvalue. It increased
that value from `2.41e-10` for the two-port baseline to `4.18e-3`, but its
worst design-geometry CRLB standard deviation was still `15.47`. On held-out
teachers 10--11 the worst value was `13.56`; practical rank remained zero.

In 72 held-out noisy nonlinear cases, unconstrained physics inversion reduced
the observation residual but worsened `C_WW` RMSE from `0.0835` (nominal) to
`0.2132`, with a 100% boundary-hit rate. Fisher gating rejected all unsupported
`C_WW` updates and exactly preserved the nominal `C_WW` error. Because the
pre-registered information gate failed, the learned initializer was not
trained in this phase.

