# Normal-DAB three-capacitance identification: current status

Date: 2026-11-15

> Historical snapshot. The capacitance-definition correction and updated validation scope are documented in the [2026-11-28 status](NORMAL_DAB_3C_STATUS_20261128.md).

## Scope

The active paper scope is the recovery of the classic terminal capacitances
`Cp`, `Cs`, and `Cps` from normal DAB PWM operation. Turn-level internal-network
recovery, GNN reconstruction, and continuous 0.1--4 MHz response recovery are
outside this scope.

## Frozen method

The final estimator uses:

`1 ns synchronous acquisition -> independent channel calibration -> 40 MHz antialias filtering -> 5 ns analysis grid -> five natural switching events / 160 unique samples -> one magnetic initial state per event -> shared Cp/Cs/Cps linear least squares -> rank, condition-number, residual, and cross-condition checks`.

The three investigated routes have distinct roles:

1. Periodic Fourier analysis reports information available at discrete PWM
   harmonics. It is not used as a continuous swept-frequency substitute.
2. Single-edge Fourier analysis explains parameter visibility. Primary events
   identify `Cp/Cps` well, secondary events identify `Cs/Cps` well, and ordinary
   single events have a long error tail for the far-side self-capacitance.
3. Multi-event time-domain estimation is the frozen parameter-output method.

## Final pre-hardware result

The final test contains eight independent closed-loop DAB conditions, twenty
fixed random seeds per condition, and two measurement scenarios (320 scored
cases). The classic-capacitance reference projected from the corrected IW+OW
COMSOL matrices is approximately:

- `Cp = 351.305745 pF`
- `Cs = 21.620713 pF`
- `Cps = 80.921715 pF` (value frozen by the final identification experiment)

Results:

| Scenario | Cases | Median max-cap error | P95 | Worst | Cross-condition event P95 | Minimum rank |
|---|---:|---:|---:|---:|---:|---:|
| Synchronous chain | 160 | 0.00396% | 0.01085% | 0.01605% | 0.02076% | 3 |
| Independently calibrated chain | 160 | 0.7517% | 2.0042% | 2.7114% | 1.7107% | 3 |

The normalized condition number is approximately 2.40 in all cases. The result
is a simulation/pre-hardware closure, not a hardware-identification claim.

## COMSOL correction

The original IW/OW electrostatic models defined insulation material with
`epsilon_r=3.5`, but the insulation domains still used the Free Space
constitutive feature. Both models were corrected by applying
`ChargeConservationSolid` to 56 insulation domains and then running 56
independent terminal source directions. The resulting IW and OW 56x56 Maxwell
matrices pass charge reconstruction, symmetry, positive-definiteness, and
field-energy checks. Relative matrix changes from the vacuum treatment are
38.49% (IW) and 37.91% (OW).

The archived inductance matrix was rejected because it had 34 negative
eigenvalues. A replacement 100 kHz 56x56 R/L matrix was extracted from COMSOL
with 56 independent 1 A coil excitations; reciprocity error is `2.119e-9`, the
minimum L eigenvalue is `0.1079 uH`, and the minimum R eigenvalue is `7.178 mOhm`.

The current approximate full-device matrix is assembled outside COMSOL as:

`Cturn = 0.21806523 * C_IW_per_m + 0.50366831 * C_OW_per_m`.

These are engineering effective lengths, not measured winding-path lengths.
Corner and lead capacitances are absorbed into them. The matrix is mapped to a
58-node Simscape network by an energy-conserving turn-midpoint transform.

## Remaining decisive work

Only hardware validation can promote the result from a simulation method to a
physical identification method:

1. synchronous measurement of `vp`, `vs`, `vps`, `ip`, and `is`;
2. independent gain, delay, and complex-transfer-function calibration;
3. independent leakage-inductance and resistance measurement;
4. probe/fixture/PCB de-embedding;
5. blind capacitance estimation before comparison with an impedance reference;
6. at least three independent remounts and multiple operating conditions.

The current calibration stress test assumes residual standard deviations of
0.02% gain, 0.03 ns delay, and 1% bandwidth. The 0.03 ns delay requirement is
particularly demanding and must be demonstrated experimentally or replaced by
an explicit measured transfer-function model.

## Repository artifact policy

Git tracks reports, plans, scripts, compact matrices, summary JSON/CSV files,
and reproducibility manifests. Multi-hundred-megabyte COMSOL `.mph` files,
raw MAT waveforms, TIFF exports, and archive bundles remain local because the
normal Git repository is not an appropriate binary-data store. Their hashes
and provenance are retained in experiment manifests.
