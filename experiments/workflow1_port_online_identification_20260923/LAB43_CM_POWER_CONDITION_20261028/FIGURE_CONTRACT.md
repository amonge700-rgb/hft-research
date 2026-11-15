# Cross-condition figures: evidence contract

Core conclusion: A six-coordinate H0-trained port model predicts both terminal common-mode current spectra under two new normal DAB operating changes, while its incremental benefit over a three-coordinate symmetric CM/DM capacitive-topology baseline is not uniform. LAB44 proves the baseline's terminal-matrix equivalence to Østergaard et al. 2020 Fig. 4; it does not reproduce that paper's extraction or magnetic topology.

Archetype: quantitative grid. Backend: saved Python preference; Python/matplotlib only. Target: IEEE double-column width approximately 183 mm; editable SVG/PDF plus 600-dpi TIFF and PNG preview.

- Figure B: 2 × 2 grid, H2/H3 by row and primary/secondary CM by column; all h1–20 discrete harmonic magnitudes, not selected peaks. Reference, frozen six-coordinate, and H0-fitted diagonal ablation shown on identical log scales. The h11–20 subband is shaded, not removed. This is the visual prediction evidence; complex-valued errors remain in Figure C and the source table.
- Figure C: quantitative overview for H1/H2/H3, primary/secondary, h1–20 and h11–20; relative **complex-spectrum** error with adjacent absolute mA labels. H1 marked development evidence; H2/H3 frozen tests. Model counts 6 versus 3. This panel tests whether cross-coupling gains are consistent, without hiding the negative secondary-side result.

Source data: saved 16,001-sample four-voltage/four-current waveforms; per-harmonic exports and 24-row summary in this directory. No harmonics excluded within h1–20. One deterministic simulation per operating point; no experimental replicates, confidence intervals, significance tests, or hardware data. Different harmonics from the same cycle are not independent replicates. Magnitude spectra do not prove phase accuracy; Figure C uses the archived complex-spectrum norm. All voltages/current signs and normalization match the scoring script.

Reviewer risks to keep visible: same 56-turn teacher and magnetic/ground background for all points; new-condition **voltage is an input** to the frozen model; H1 helped develop the study and is not a blind holdout; the six-coordinate model is not uniformly better than the diagonal ablation; h21–40 is outside the chosen model band and is not silently included in a 0.1–2 MHz claim.
