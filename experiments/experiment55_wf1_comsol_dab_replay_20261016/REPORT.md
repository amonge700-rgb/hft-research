# EXP-055 | COMSOL distributed teacher driven by archived DAB bridge voltages

Date: 2026-10-16. WF1. This is a completed **one-way boundary-voltage replay**, not a coupled COMSOL–Simscape solve or hardware validation.

## Question and correction from the author

Can a three-capacitance port model recover an equivalent of the detailed COMSOL winding network when driven by a DAB operating waveform? The generator **must not contain the same three capacitors** as the estimator. The earlier attempt to insert three lumped capacitors into the R21a model was stopped before simulation and is superseded for this scientific question.

## Data flow and code

1. `export_dab_voltage.m` reads only the archived EXP-054 `wf1_refswitch_80us_20261016.mat`, without another DAB run, and exports the actual simulated bridge-voltage sensor records `Vpinv.csv` and `Vsinv.csv`. Both have 19,685 points over 80 µs. Input artifact SHA-256 is `7B819A89D854554B9C1C0B4F695330E023989967004F5A70D4E3DB68161DE128`.
2. `run_replay.py` takes the last complete primary rising-edge-to-rising-edge cycle: 57.197067–71.482781 µs, 70.000002 kHz; peak voltages about 380.63/300.61 V. Previous-cycle normalized RMS waveform difference is 0.3517%, so the chosen cycle is nearly, but not exactly, periodic. It resamples that cycle to 8192 points and computes its Fourier coefficients. No edge time is prescribed or adjusted here.
3. The teacher is the **full** 4+4-turn COMSOL Maxwell 8×8 C and magnetic 8×8 L matrices for each of seven EXP-045 geometries. EXP-049's verified 10-node midpoint mapping and nodal elimination compute the two port currents at each harmonic. The full matrix, not any three-capacitance truth circuit, generates observations.
4. The estimator receives the two port voltage coefficients, the resulting full-network port currents, and a declared *exactly known* magnetic/background network. It subtracts the current of that known network and fits only `Cp,Cs,Cps` via the usual three-column port design matrix. It never receives the teacher's capacitance matrix or three-parameter reference values. Harmonics through 5 MHz fit; 5–10 MHz are held out. The independent numerical reference is the 100 kHz two-port difference between the full network and the magnetic-only network, not an input to fitting.

Reproduce in this directory with `D:\高频变压器\.venv-gnn\Scripts\python.exe run_replay.py`. Outputs: `results.json` and `results.csv`. The script imports only the already audited network stamping functions from EXP-049 and reads EXP-045's frozen matrix package.

## Results

| Geometry | max of three parameter errors vs 100 kHz reference | held-out 5–10 MHz capacitance-current error |
|---|---:|---:|
| baseline | 0.0472% | 0.0264% |
| P2 axial −0.05 mm | 0.0439% | 0.0249% |
| P2 axial +0.05 mm | 0.0507% | 0.0276% |
| S2 radial −0.1 mm | 0.0483% | 0.0271% |
| S2 radial +0.1 mm | 0.0464% | 0.0259% |
| both windings radial −0.1 mm | 0.0488% | 0.0282% |
| both windings radial +0.1 mm | 0.0459% | 0.0251% |

Baseline reference `[Cp,Cs,Cps] = [6.238659, 3.876160, 2.959102] pF`; fit `[6.239155, 3.875635, 2.960499] pF`. The real/imaginary stacked design has rank 3, singular values `[0.00119681, 0.00056660, 0.00038504]` in the declared pF coordinate scaling, condition number 3.108. All seven share the same voltage design and rank 3. The reference values are for this COMSOL geometry/grounding, **not** the Liu sample or a measured DAB transformer.

## Interpretation and hard limits

This is a successful *cross-model numerical equivalence and code-chain check* for the declared 4+4-turn linear network, common-reference terminal connection, single replayed DAB waveform, known magnetic background, noiseless ideal port measurements, and 0.07–10 MHz analysis band. It is stronger than fitting a three-capacitance teacher with a three-capacitance estimator. The small full-port residual alone is not evidence of physical capacitance truth; the independent parameter-reference comparison above is essential.

It does **not** yet establish deployable online identification. The COMSOL network was driven by saved DAB voltages **after** the R21a simulation; it did not feed its current back into the bridge. No independent secondary current sensor, bandwidth/fixture calibration, magnetic uncertainty, noise, or hardware was included. EXP-045 validated the baseline at 0.1/1/10 MHz field anchors, not continuous frequencies or the six perturbed teachers in the frequency domain. The R21a switch-copy edges (~1.25–1.44 ns) are model output, not measured hardware. The exact background supplied to the estimator is an optimistic assumption; relaxing it is the next decision, not something this fit resolves.

Conclusion: **the three-capacitance port representation can approximate these specific COMSOL distributed teachers within this band and connection, but its accuracy on a physical DAB transformer and its observability with imperfect online measurements remain unproven.**
