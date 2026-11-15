# EXP-040: ideal PWM GNN incremental value

User steering: evaluate GNN in the ideal model first. Do not advance real-noise,
background or hardware validation in this experiment. Zero skew is a primary
condition; prescribed 20/30 ns skew is a paired comparison, not a requirement.

Freeze EXP-039 task basis, 12 parameters, waveform, four measured currents,
noise and gain calibration prior sigma=0.001. Fit rising samples only. Same
physical state appears in both skew conditions; noise draws are independent.
Training geometries 0--7, validation 8--9, test 10--11. Test geometries are held
out from this training, but are not new unseen geometries in the project.
All supervised training examples use exact matrix-network labels, not new
transient COMSOL results. Known nominal C/L and task basis are available to all
methods. Current true C/L, falling samples and test labels are not model inputs.

GNN predicts only a 12-dimensional initializer for the physical solver.
Controls: nominal/no-update; zero initializer; linearized physical initializer;
MLP initializer with identical graph/measurement information. Compare direct
learned output, 8-step budget and 80-step budget with the same solver/objective.
Identical gain prior for every optimized method; learned initializer is not
added as a penalty. Record forward evaluation counts and inference times.
Learned models use three fixed training seeds and equal ensemble sizes.
Model selection and input normalization use validation/training only.

Separate learned-regularization arm: compare a zero-centered Gaussian surrogate
with sigma=0.1/sqrt(3) against MLP/GNN-centered diagonal target regularizers.
Their sigma is validation-ensemble prediction RMS error, floored at 0.02.
All three use the same 80-step solver and gain prior. The learned centers depend
on the same observation as the data likelihood; this is a heuristic shrinkage
estimator, not an independent Bayesian prior or additional Fisher information.
Do not double count those rows as new measurements. This arm is reported apart
from the initializer-only comparison.

Assess first-three target coordinates, physical internal-node voltages, all
16 cross-winding edge displacement currents, held-out falling current residual,
objective value and optimizer diagnostics. A better port fit alone is not gain.
Any graph-specific claim requires comparison with MLP and the linear initializer.
For a pilot meaningful accuracy gain require >=10% paired mean improvement in
target RMSE and internal displacement-current error, without worsening the
held-out residual, in BOTH skew groups. Report bootstrap uncertainty and all
cases; 24 cases/group are a pilot, not broad geometry-generalization evidence.
Speed claim requires reduced forward evaluations at comparable final accuracy;
training/data-generation cost and known-geometry feature cost are disclosed.

Checks: adapter waveform equivalence, graph permutation invariance, disjoint
split IDs, reproducible seeds, finite values, and independent output metrics.
Interpretation: initialization changes convergence/cost; supervised prior can
change finite-data error; neither creates additional measured Fisher rank.
