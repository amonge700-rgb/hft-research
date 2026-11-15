# Figure QA

- Python/Matplotlib only; existing experiment workflow retained. Quantitative grid; claim and bounds defined in CONTRACT.md before plotting.
- All 16 development cells and all 8 validation method/case combinations shown. No samples excluded. Heatmap statistic is maximum of three marginal P95 values, not P95 of the per-trial maximum.
- Each development cell: 12 devices × 10 random seeds. Validation cell: same 12 devices × 20 new seeds. These are simulation repeats, not independent physical specimens. No confidence intervals or hypothesis tests are displayed.
- SVG/PDF editable text; PNG 600 dpi; exact width 183 mm (183/25.4 inches). Static validator's 4648.2 mm warning is an expression-parsing false positive. PNG serves report preview; no TIFF submission requested. Log plots use strictly positive saved errors; all plotted values inspected.
- Static preflight: 11 pass, 3 warnings, 0 failures. Rendered previews inspected; validation legend repositioned to avoid a data point. Shared log color scale and explicit numerical labels used for both heatmaps.
- Source data: three results folders' summary.json and trials.csv. No image manipulation or generated numerical observations in plotting script. Report, not a target-journal submission package.
