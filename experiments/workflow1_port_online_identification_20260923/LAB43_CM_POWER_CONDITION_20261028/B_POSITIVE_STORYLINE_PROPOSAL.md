# Contribution-first restructuring proposal (author review draft)

Paper type: **model/method paper with numerical validation**, not a hardware-demonstrated online sensor paper. This file proposes a rewrite; it does not change `manuscript_ieee_draft_20261007.tex`.

## One-sentence argument

An energy-consistent four-terminal CM/DM capacitance representation can be fitted from a normal DAB PWM operating point and, with its parameters frozen and new terminal voltages supplied, predict both-side transformer CM-current spectra under different bus and power-flow conditions without re-solving the 56-turn winding network.

## Terminology contract

Use **six energy-matrix coefficients** (not six independently recovered physical capacitors), **normal PWM identification** (not arbitrary injected diagnostic sweep), **conditional four-terminal current/voltage measurement configuration** (not proven deployable hardware), **new-condition voltage-driven current prediction** (not pre-switching forecast or EMI suppression), and **0.1–2 MHz harmonic band** (not broadband validity to 4 MHz). [LAB44](../LAB44_PUBLISHED_BASELINE_INFO_20261029/REPORT.md) establishes that the three-coordinate comparator is the **Østergaard-type symmetric CM/DM capacitive topology** in terminal form, not a published `Cp,Cs,Cps` circuit or reproduction of its offline extraction. H1 is development evidence; H2/H3 are frozen tests. These definitions can be stated once in Methods and kept consistent thereafter.

## Title options

1. *PWM-Based Identification of an Energy-Consistent Capacitance Model for Cross-Condition Common-Mode Current Prediction in DAB Transformers* (recommended; says what was tested).
2. *Energy-Consistent Common-/Differential-Mode Capacitance Modeling for DAB Transformer Current Prediction* (shorter, less explicit about the identification contribution).
3. *Identifiability-Guided Energy-Equivalent Capacitance Modeling for DAB Transformers* (**do not use**: LAB44's fixed-background information audit did not align the three energy-capacitance directions with the three leading Fisher directions).

## Three contributions and matching evidence

1. **Representation:** a symmetric three-voltage-mode/four-terminal energy matrix with six coefficients, and a power-consistent voltage/current transformation. Evidence: derivation and a legible Figure A; compare against existing CM/DM representations without claiming the decomposition or Schur complement is new.
2. **Normal-PWM identification conditions:** the observable-direction/rank analysis links CM excitation and four terminal-current sensing to recoverable matrix coefficients. Evidence: a concise proposition plus an information/singular-spectrum panel from existing audited experiments. LAB44's Fisher check rules out the stronger claim that the three derived energy capacitors are simply the three highest-information directions. Do not claim a hardware-measured natural 20/30 ns leg skew or a robust 19-parameter joint estimator based only on regularization.
3. **Cross-condition use:** fit once at H0, freeze the coefficients, then use H2/H3 four-terminal voltages to predict primary and secondary CM spectra. Evidence: Figure B and Figure C, with 0.1–2 MHz complex-spectrum errors H2 6.25/5.56% and H3 6.47/5.66%. The diagonal ablation comparison must be shown honestly: primary six-coordinate results are a little better, secondary H2/H3 a little worse.

## Provisional abstract (not submission-ready)

*The parasitic-capacitance response of a high-frequency transformer affects common-mode currents during normal dual-active-bridge (DAB) switching. This paper develops an energy-consistent four-terminal capacitance representation in three common-/differential-mode voltage coordinates and examines its identification from normal PWM voltage and current waveforms. A measurement-aware rank analysis relates the available common-mode excitation and terminal-current channels to the recoverable model coefficients. In a closed-loop DAB simulation using a 56-turn distributed winding network as the reference, coefficients identified at one operating point are held fixed while measured terminal voltages at new operating points drive both-side common-mode current predictions. Across a 0.1–2 MHz PWM-harmonic band, the complex-spectrum errors are 6.25% and 5.56% under a +10% secondary-bus change, and 6.47% and 5.66% after power-flow reversal, for the primary and secondary sides respectively. A matched symmetric CM/DM capacitive-topology baseline shows that the extra coupling terms do not yield a uniform accuracy gain; the results establish the usefulness of the compact frozen predictor within the tested numerical setting.*

The last sentence is deliberately precise. If an actual published-circuit baseline or hardware data later demonstrates a specific benefit, replace it with that result; do not quietly remove the currently mixed ablation outcome.

## Introduction argument chain and section order

1. Engineering hook: DAB switching excites transformer terminal CM current; direct multi-turn resolution is expensive for operating-point studies.
2. Existing transformer CM/DM and energy-based models show the physical importance of capacitive pathways, but a model useful for normal-PWM extraction and **frozen cross-condition CM prediction** needs a measurement-aware protocol. Cite Østergaard, Fu, Liu accurately; do not call all prior models structurally inadequate without a matched test.
3. Present the four-terminal energy coordinates and the observability question as a coupled modeling/measurement contribution, not a catalogue of algebraic tools.
4. State the three contributions above; preview H2/H3 numerical predictions and the fair ablation without claiming blanket superiority.

Suggested body: Introduction → CM-current mechanism/measurement plane → energy-consistent modal model → normal-PWM estimation and information analysis → frozen cross-condition numerical validation → focused discussion/conclusion. Put the H2/H3 result before lengthy sensitivity scans.

## Existing manuscript material: proposed triage

| Current item in `manuscript_ieee_draft_20261007.tex` | Treatment |
|---|---|
| Fig. `energy_topology`, core model equations | Keep the derivation, simplify the caption, and use [new editable Figure A](../LAB44_PUBLISHED_BASELINE_INFO_20261029/figures/figure_A_DAB_CM_DM_model.pdf) as the first-pass DAB connection/modal-model concept. The existing detailed network figure may be retained as a second model panel or supplement. |
| Fig. `model_comparison`, 12 matrix-device representation test | Keep as a compact representation-capacity support figure or supplementary; not proof of a fair estimator advantage. |
| Figs. `fixed_background`, `joint_background`, `skew_information` | Merge to one concise measurement/information story; move detailed gain/noise/skew matrices to supplement. Retain the fact that skew was prescribed. |
| Fig. `closedloop56`, `harmonic_audit` | Use only the minimum needed to establish numerical setup and chosen band. Do not let within-condition diagnostics replace holdout prediction. |
| Existing H1 frozen table | Update to H1/H2/H3 with the 24-row source table; identify H1 as development. |
| New Figure B/C | Put at the center of Results; use the exact generated PDF/SVG and its figure contract/QA. |
| Fig. `platform_record` COMSOL/MATLAB screenshots | Move to supplementary/provenance, not a primary result figure. |

## Decision gate before a full manuscript rewrite

The published *capacitive subnetwork* topology has now been mapped exactly to the same-H0 three-coordinate comparator; there is no longer a need to invent a new baseline merely for this taskbook. Because H2/H3 primary gains are small and secondary scores favor the comparator, the paper should center on the normal-PWM **identification-and-frozen-prediction protocol**, not a blanket model-superiority claim. A complete reproduction of the published offline extraction/magnetic circuit or an additional Lu/Liu circuit is optional future work, not an achieved result. Hardware remains a separate evidence stage. The author should approve this framing and Figure A/B/C placement before editing the open LaTeX draft.
