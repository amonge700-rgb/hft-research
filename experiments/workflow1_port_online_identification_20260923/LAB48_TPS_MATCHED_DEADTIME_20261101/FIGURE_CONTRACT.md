Core conclusion: At the tested, approximately power-matched numerical operating points, TPS increases the weakest conditional voltage-information direction and gives a more transferable frozen CM-current predictor than SPS.
Figure archetype: quantitative grid.
Target/output: experiment report, not submission-ready journal claim; 183 mm x 82 mm; SVG/PDF/PNG.
Backend: Python, project-saved preference.
Panel a: all six singular values of the h1–20 four-current design, same raw units and magnetic/ground background.
Panel b: both-side CM complex-spectral percentage error for the two cross-modulation predictions and the prespecified +10% TPS bus holdout; absolute mA errors are in the adjacent report table.
Evidence hierarchy: panel b is the predictive outcome; panel a explains the direction-level information difference.
Statistics: one deterministic simulation per point; no repeats, confidence interval, or p-value; percentages are L2 complex-spectrum errors over all 20 harmonics.
Source data: results.json, holdout_results.json and the three 16,001-row raw four-terminal CSV files. No omitted harmonics inside h1–20.
Integrity/risk: the TPS operating point was fixed after an exploratory pilot, current references differ, power is matched only within 5%, and the 100 ns commanded dead time does not prove ZVS or device safety. Neither panel is experimental hardware evidence.
