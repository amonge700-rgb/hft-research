# Baseline comparison: what has actually been tested

The common training set is H0 h1–20. Both fitted models use the same three voltage modes, four terminal-current observations, magnetic/ground background, voltage inputs at H1/H2/H3, and complex-spectrum metric. The six-coordinate model has six symmetric energy-matrix coefficients. The nested baseline sets the three off-diagonal coefficients to zero and fits the remaining three on H0. [LAB44](../LAB44_PUBLISHED_BASELINE_INFO_20261029/REPORT.md) proves that this diagonal capacitance matrix is **exactly the four-terminal capacitive subnetwork topology** of [Østergaard et al. 2020, Fig. 4](https://findresearcher.sdu.dk/ws/portalfiles/portal/183171243/A_new_transformer_model_with_separate_common_mode_and_differential_mode_capacitance_IEEE_PDF_eXpress_approved_2.pdf): `C1` across primary DM, `C2` across secondary DM, and `C12` between ideal half-winding midpoints. Both models are frozen after H0. This is a published **capacitive topology** comparator, not reproduction of that paper's offline extraction or ideal magnetic model and not the Lu/Liu classic three-capacitance circuit.

| New condition | Side | 0.1–2 MHz six / diagonal | 1.1–2 MHz six / diagonal |
|---|---|---:|---:|
| H1, −10% secondary bus; development | Primary | 6.18 / 6.59% | See source CSV |
| H1 | Secondary | 5.45 / 5.96% | See source CSV |
| H2, +10% secondary bus; frozen | Primary | 6.25 / 6.67% | See source CSV |
| H2 | Secondary | 5.56 / 5.15% | See source CSV |
| H3, reversed power flow; frozen | Primary | 6.47 / 6.64% | See source CSV |
| H3 | Secondary | 5.66 / 5.32% | See source CSV |

The six-coordinate model wins all three primary-side comparisons but loses the H2/H3 secondary-side comparisons. This is evidence for a compact, transferable **predictor**, not evidence of a uniform performance advantage from CM/DM cross terms. A lower H0 training residual cannot substitute for this frozen comparison.

The taskbook's *one published low-order capacitive topology* comparison is now implemented by exact terminal-matrix equivalence, with the same H0 fit and H2/H3 prediction data. Figure C is relabeled `Symmetric CM/DM (3)` accordingly. A separate Lu/Liu asymmetric topology or the complete Østergaard ideal magnetic/extraction workflow remains unimplemented and must not be implied. No published paper's numerical error is compared across incompatible specimens or frequency ranges.

Source of every reported number: [24-row summary](B_CROSS_CONDITION_RESULTS.csv), [H1](results_bus90.json), [H2](results_bus110.json), [H3](results_power2.json). See [figure contract](FIGURE_CONTRACT.md) for endpoint and metric definitions.
