# WF1 main experiment: closed-loop R21a DAB with COMSOL 4+4-turn network

Date: 2026-10-16. Status: setup; no result claimed before run.

## Hypothesis

Replacing the ideal transformer/leakage branch of an independent MathWorks R21a DAB *copy* with the EXP-045 baseline COMSOL 8x8 L and Maxwell C network should yield two measurable bridge-port currents. Only the estimator, not the forward circuit, may contain a three-capacitance Pi model. The 100 kHz port-equivalent reference is scored after estimation and never supplied to it.

## Fixed implementation

- Baseline EXP-045 open-domain, 2.5 µm static Maxwell C and fine-mesh static L; four primary plus four secondary turns. Copper R follows the already audited EXP-049 conductor geometry and conductivity. No synthetic Cp/Cs/Cps is inserted.
- 8-turn full-L Simscape component is copied from EXP-013 without altering its constitutive law. A new 10-node matrix-capacitance component implements `i=Cnode dv/dt`, `Cnode=D C8 D^T`, exactly preserving COMSOL midpoint electrostatic energy. It is not approximated with positive two-terminal capacitors; the mapped matrix has positive off-diagonal entries.
- Primary and secondary four endpoints connect to the existing R21a bridges. Both winding returns and the COMSOL chassis reference are tied to the model's declared electrical reference, matching EXP-049's *common-reference* port definition; this is a modeled terminal condition, not an assertion about an isolated hardware DAB.
- Two ideal current sensors sit between bridge outputs and *all* network branches. The old R21a controller and switch model remain as in EXP-054. Simulation 80 µs, maximum step 5 ns, all Simscape states logged.

## Acceptance/negative result

First accept correct C/L dimensions, symmetry/passivity, energy identity, terminal orientation and compile. Then accept finite 80 µs simulation and extract Vp,Vs,Ip,Is from actual sensors. Only then run online three-capacitance estimation on a single DAB operating interval. Report rank, estimated vs separately computed COMSOL port reference, held-out current error, and run failures. If model cannot compile or is unstable, preserve the full first error and do not substitute a lumped three-capacitance truth circuit.

## Scope

This is a numerical circuit integration using a 2-D idealized COMSOL model, not experimental validation. Fixed, linear magnetic material is not authenticated at 380/300 V drive; any large-signal results are conditional model outputs. Sensor bandwidth, fixture de-embedding, real gate waveforms and physical three-capacitance truth remain unresolved.
