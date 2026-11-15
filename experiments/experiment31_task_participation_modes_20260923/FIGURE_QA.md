# EXP-031 figure QA

- Core conclusion: task-participation coordinates improve held-out Fisher
  conditioning but remain below the practical threshold and do not make
  unconstrained inversion reliable.
- Archetype: quantitative grid.
- Backend: Python/matplotlib only.
- Panel a: signed edge weights of the three task modes.
- Panel b: held-out per-geometry conditional Fisher comparison and fixed
  practical threshold.
- Panel c: nonlinear physics-inversion errors; all 72 states per basis are
  retained in source data, with display outliers hidden only in box rendering.
- Split: teachers 0--7 basis construction, 8--9 development, 10--11 held out.
- Exports: editable SVG, PDF, 600-dpi TIFF and 300-dpi PNG.
- Boundary: states are sampled in each basis's normalized coordinate system;
  cross-basis internal-task error magnitudes are not a matched-state comparison.

