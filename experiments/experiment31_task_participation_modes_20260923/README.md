# EXP-031: task-participation capacitance modes

EXP-031 tests whether the failure of axial `C_WW` localization is partly a
coordinate-choice problem. It compares:

1. the lower/middle/upper geometric modes from EXP-028;
2. three capacitance modes learned **without labels** from the sensitivity of
   internal voltage, cross-winding displacement current and electric-energy
   outputs of the full turn-level model.

Both bases are normalized so one coordinate unit produces the same RMS
cross-winding-edge log change. Task modes are constructed only from COMSOL
teachers 0--7. Teachers 8--9 are used for development checks and 10--11 remain
held out for the final Fisher and nonlinear tests.

The measurement design, channel noise, bandwidth, tap loading, practical
Fisher threshold and rejection semantics are inherited from EXP-030. A learned
inverse model is trained only if the held-out practical information rank is
non-zero and useful.

```powershell
python -m pytest test_exp31.py
python run_exp31.py --cases 12 --seeds 3
```

## First formal result (2026-09-23)

On held-out teachers 10--11, the task-participation basis increased the
worst conditional minimum eigenvalue from `0.03477` (geometric basis) to
`0.11439`, and reduced the weakest CRLB standard deviation from `5.36` to
`2.96`. This is a real coordinate-design gain, but practical rank remained
zero because the required eigenvalue is `100`.

Across 72 noisy states per basis, unconstrained physics inversion produced a
task-coordinate RMSE of `0.1928`, compared with `0.0831` for no update, and
increased displacement-current error from `0.1946` to `0.3027`. The Fisher
gate therefore rejected every target-coordinate update. The GNN stop/go gate
did not pass.

