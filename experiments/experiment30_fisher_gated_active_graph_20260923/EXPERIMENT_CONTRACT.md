# EXP-030 experiment contract

## Claim under test

A cost-constrained pair of complementary internal observations can increase the
worst-geometry information for axial cross-winding-capacitance modes, while a
Fisher gate prevents unsupported internal localization even when a nonlinear
solver achieves a good port fit.

## Acceptance gates

1. No more than two auxiliary channels; cost <= 2.2.
2. On every held-out geometry, conditional `C_WW` practical rank is three at
   the 0.1-standard-deviation threshold.
3. Each `C_WW` log-coordinate has Monte Carlo RMSE <= 0.1.
4. Report bias, 90th/95th absolute-error quantiles, boundary-hit rate and
   rejection rate; response error alone cannot pass the experiment.
5. Internal cross-winding displacement-current and internal-voltage errors must
   improve relative to the nominal model.
6. A learned initializer is accepted only if it improves internal-coordinate
   errors over multi-start physics on held-out geometries under the same sensor
   and computation budget.

## Figure contract

- Core conclusion: paired active observations improve the weakest internal
  information direction, while the information gate exposes whether that gain
  is practically sufficient.
- Archetype: quantitative grid.
- Backend: Python/matplotlib exclusively.
- Hero evidence: worst-geometry conditional Fisher minimum eigenvalue for all
  feasible designs.
- Validation: held-out nonlinear `C_WW` error and internal-task error.
- Robustness: per-geometry values, realistic noise, bandwidth and tap loading.
- Reviewer risks: pooled-Fisher optimism, geometry leakage, ideal sensors,
  reporting port fit without internal accuracy.

