# EXP-039 WF1-to-WF3 PWM bridge

Question: do WF1 four-terminal PWM measurements constrain WF3 internal modes?
This is a prescribed-waveform linear-network simulation, not measured PWM or
closed-loop switching hardware. No source workflow is modified.

Reuse EXP-034 voltage, incidence, node map, sensor, noise and event indices.
Use 24*voltage: 0--48 V terminal potentials, +/-48 V winding differential,
100 kHz, 40 ns edges, 50 MHz sensor, 64-cycle averaging noise assumption.
Compare zero skew and prescribed 20/30 ns skew. Retain all four measured
modal currents. Fit rising-event samples; reserve falling-event samples.
Noise is independent post-filter noise as in WF1, not general correlated noise.

Targets: three EXP-031 geometric or frozen task coordinates. Four other
physical modes, a common resistance scale, and four gains are nuisances.
This is a 12-parameter bridge baseline, not the WF1 19-parameter estimator.
Report conditional singular values via nuisance SVD projection, separately
with and without gain calibration prior sigma=0.001. Practical rank uses
singular value >=10 (CRLB directional std <=0.1 in declared coordinates).
Graphs 10/11 were previously used in this project; call them evaluation
geometries, not newly unseen devices. No basis re-selection on these graphs.

Checks: zero-update waveform equivalence with EXP-034; finite-difference
step stability; time/full-FFT Parseval equivalence; damped multistart
nonlinear fits on identical synthetic states with recorded seed. Never sum
edge and Fourier information from the same samples as independent evidence.
Primary output: runnable adapter, Fisher audit and pilot nonlinear validation.
The gate is diagnostic; no automatic proof of impossibility or GNN exclusion.
