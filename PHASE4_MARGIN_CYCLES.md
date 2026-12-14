# Experimental automatic fit-margin/C2 cycles

Continue commit `57dbc21`, `phase4_fit_margin/final.pt` (iteration 22). Restore
the complete 15914-parameter network, original optimizer, grids, physical-log
scalars and all original initial guards. No solver, physical kernel, UV cut,
integral, formal threshold or acceptance gate changes.

`scripts/phase4_margin_cycles.py` automates up to five primary-budget updates.
Each cycle reuses the verified cheap sequential QP and nonlinear initial audit,
bounded sigma0 profiling, increasing local C2 feasibility search, then one fresh
MC=100000 / seed=7 / Ymax=10 real BK candidate. All five target rapidities and
all original zero-margin ordering losses/protections remain active. A failed
real candidate stops the loop and restores the last accepted model and complete
optimizer state. Only the final selected state receives one 500000-point check.

Eight original-loss evaluations measure repeatability at the source point.
The numerical search allowance is the larger of eight observed spreads and
1024 FP64 epsilons times the loss scale. A separate conservative search reserve
retains 1% of the candidate's available fitting margin. The latter is an
optimization budget, not a claimed measured numerical error. Both are logged;
the formal original-loss ceiling remains exactly 2.2999.

The cheap joint direction computes original-model dLoss/dtheta divided by
dLoss/dlog(C2) at the profiled fitting boundary. It is a local descent direction
for negative log(C2 upper bound). It uses no real-BK coupling derivative.
Every resulting state must pass the full nonlinear initial audit; actual C2
profiling determines whether it opens useful new space. A linear prediction
alone never admits a candidate into the real BK calculation.

The existing `CheapSearch.attempt` accepts this explicitly labeled cheap
objective gradient; its default original-data direction is unchanged. The
full neural parameter space, original network metric and regularized physical
amplitude metric are retained. No low-dimensional shape model is introduced.

All intermediate cheap states remain provisional. Per-cycle primary-budget
accepted checkpoints are independently saved, with high-budget validation
pending until the final check. Source gradients are never used for prediction;
uncomputed current-point BK gradients are explicitly null in checkpoints.
The complete restored SGD state is retained; manual QP parameter updates do
not pretend to update SGD momentum.

```bash
PYTHONPATH=src:.testdeps:scripts python -u scripts/phase4_margin_cycles.py
PYTHONPATH=src:.testdeps:scripts python scripts/verify_phase4_margin_cycles.py
PYTHONPATH=src:.testdeps:scripts python scripts/report_phase4_margin_cycles.py
```

Existing output directories are protected. Complete native replay tensors,
network/optimizer checkpoints and amplitude Jacobians remain in the formal-run
sibling `phase4_margin_cycles/`. Portable measurements, plots, all candidate
decisions and SHA256 hashes are archived in
[the measured report](results/phase4_margin_cycles/RUN_REPORT.md).

The original loss uses the original frozen DIS model. It is not a fresh true
HERA chi2 evaluation. Historical strict gradient acceptance remains unpassed;
primary-budget descent and final spectral protection do not replace that gate.
No positive-spacing ordering branch is started in this experiment.

The actual primary-budget run completed five protected cycles, iteration
22 -> 27. C2 changed 0.7701824575574844 -> 0.8132827956378252, and joint
spectral loss changed 7.594283289481153 -> 5.780010153402957. Y10 negative
points decreased 355 -> 330 and rises 167 -> 142. The final high-budget
comparison, complete original-loss and ordering metrics are in the measured
report; intermediate states did not receive separate high-budget checks.

The single final 500000-point check passed all existing improvement and
protection criteria. Joint spectral loss decreased 7.643685764338633 ->
5.832392427754987; Y10 negative points decreased 353 -> 329 and rises
163 -> 138. Negative spectra and all three active ordering violations remain.
There is no claim of complete physical restoration or a new gradient gate pass.

Forty-seven cheap candidates were checked; seventeen failed the unchanged
original fitting-loss cap before any native BK calculation. The final original
loss is 2.299887540682784, sigma0 remains approximately 80, and the final
protected Y0 curvature residual is -0.008038730375315058. Cheap joint directions
won the first two cycles; ordinary data-restoration candidates won the last
three. No single direction type is presumed universally better.

Actual process time was 853.21 seconds (14.22 minutes), including five primary
candidate flows of approximately 102 seconds each and the one final high-budget
flow of 233.38 seconds. There were zero native BK backwards. The final state is
iteration 27. C2 increments decreased over the run; local optimality was not
established because the requested five-cycle budget was reached.
