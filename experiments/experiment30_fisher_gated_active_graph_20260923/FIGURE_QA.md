# EXP-030 figure QA

- Core conclusion: paired taps strongly improve the weakest conditional
  information direction, but the practical threshold remains unmet; Fisher
  gating prevents unsupported `C_WW` updates.
- Archetype: quantitative grid with the OED ranking as the hero panel.
- Backend: Python/matplotlib only.
- Source data: `results/design_audit.csv` and `results/monte_carlo.csv`; no rows
  were excluded.
- Split: teachers 0--9 for design; teachers 10--11 for held-out validation.
- Monte Carlo: 3 seeds, 12 states per seed per held-out geometry (72 states).
- Boxes show the empirical distribution; the center line is the median and
  whiskers use matplotlib's default 1.5-IQR rule. Outliers are hidden only in
  display and remain in the source CSV and numerical summaries.
- Exports: editable SVG, PDF, 600-dpi TIFF, and 300-dpi PNG.
- Interpretation boundary: sensor noise, bandwidth and capacitive loading are
  modeled, but this remains simulation-only and not a hardware calibration.

