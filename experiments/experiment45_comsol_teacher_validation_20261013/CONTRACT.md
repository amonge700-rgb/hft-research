# EXP-045 COMSOL teacher verification and extension

Date: 2026-10-13. User authorizes representative mesh/boundary verification,
six physical perturbation teachers, independent frequency anchors and open-source
discovery. Keep old raw models/matrices unchanged.

Gate 1: inspect geometry units, materials, terminal/coil bindings and actual
excitation/energy definitions. Confirm turn selections after geometry rebuilds.
Gate 2: g00, g11 and the baseline (1.5/0.25/0) with medium/fine meshes; important
matrix entries (>=1% of maximum mutual) and diagonals change <1%. Report weak
terms/eigenmodes separately. Enlarge truncated domain without moving the physical
ground/core. Native terminal-charge C must match mixed-voltage field energy;
L must match independently specified mixed-current energy.
Gate 3: build six physical perturbations around the baseline, not artificial
EXP-031 modal perturbations; require nonoverlap, energy consistency and convergence.
Gate 4: frequency field/circuit anchors must share reference, connectivity,
current definitions and loss assumptions; no silent comparison of unlike models.

Failed teachers do not enter new training. A gate failure is retained evidence.
Separate numerical PDE verification from physical assumptions and hardware validation.
Final dense-family publication requires exactly seven labels and matrices; an
incremental passing prefix is not a completed dataset. Only
`results/verified_dense_manifest.json` may certify completion; the older
ordinary-fine manifest is intermediate and superseded.
Frequency acceptance is a separate baseline-only receipt. Static acceptance of
six perturbations must not be promoted to their frequency/PWM acceptance.
No label or manuscript may remove the stated ideal material/geometry scope.
Open-source candidates require license, source/model availability and validation
inspection before adoption; public commercial examples are not necessarily open source.
