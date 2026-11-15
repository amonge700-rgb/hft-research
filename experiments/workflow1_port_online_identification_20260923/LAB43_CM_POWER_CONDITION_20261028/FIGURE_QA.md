# Figure B/C visual and data QA

Date: 2026-10-28. Source: `plot_cross_condition.py`, the three `per_harmonic_*.csv` exports, and `B_CROSS_CONDITION_RESULTS.csv`. No DAB simulation was rerun to make the figures.

| Check | Result |
|---|---|
| Source-figure validator | 13 PASS, 1 WARN, 0 FAIL. The warning is an unrecognized log guard; the script explicitly rejects nonfinite or nonpositive plotted magnitudes before applying log scale. |
| Render inspection | Both PNG previews opened and inspected. Labels, legends, bar annotations, and axes are legible with no apparent clipping or overlap. |
| Output | Editable SVG/PDF, 600-dpi LZW TIFF, and PNG for each figure. |
| Data integrity | Figure B plots every h1–20 point for H2/H3 on both sides; no cherry-picked peaks. Figure C uses the same complex-spectrum errors as the 24-row CSV and includes H1 as development evidence. |

Figure B plots **magnitude**, so it does not by itself establish phase agreement. Figure C scores the **complex** spectrum and annotates absolute errors in mA. The reference and both predictions often overlap visually because their aggregate error is small; Figure C gives the discriminating comparison. H1 is not a blind holdout. Each condition is one deterministic numerical run, not an independent hardware replicate. The six-coordinate model is not uniformly superior to the diagonal ablation, especially on the secondary side.

Figure B: [PDF](figures/figure_B_cross_condition_CM_spectra.pdf), [PNG](figures/figure_B_cross_condition_CM_spectra.png). Figure C: [PDF](figures/figure_C_model_ablation.pdf), [PNG](figures/figure_C_model_ablation.png).
