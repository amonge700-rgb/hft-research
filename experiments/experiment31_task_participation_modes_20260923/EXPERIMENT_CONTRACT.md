# EXP-031 experiment contract

## Claim under test

Internal-task participation can define a more useful low-dimensional
cross-winding-capacitance coordinate system than purely axial geometric
partitioning, without changing the measurement hardware or relaxing the
practical uncertainty threshold.

## Fixed comparison

- Same `P2 + P4` measurement, bandwidth, noise and loading model as EXP-030.
- Same four nuisance modes: adjacent-turn capacitance, turn-to-reference
  capacitance and two positive-definite inductance modes.
- Three target coordinates in every method.
- Equal RMS cross-winding-edge log-change scale per coordinate.
- Basis construction: teachers 0--7 only.
- Held-out evaluation: teachers 10--11 only.
- Practical rank threshold: conditional eigenvalue >= 100.

## Stop/go rule

Train a Fisher-gated GNN only if the task basis provides non-zero held-out
practical rank and nonlinear estimation improves over the nominal prior. If
not, report the negative result and retain the reject-update policy.

