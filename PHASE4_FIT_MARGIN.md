# Experimental Phase4 fit-margin restoration

Continue `5c9ddb0`, `phase4_c2_frozen/final.pt` (iteration 21). The 15914-parameter
network architecture, original initial guards, scalar ranges, original training
loss ceiling 2.2999, five target rapidities and all spectral protections are kept.
No BK solver, kernel, UV cut, integral or acceptance gate is changed.

The previous direction's worst linear prediction was -0.0023504461, versus
the actual protected curvature residual +0.0011796896. The same worst row at
k=97.274722 was already active. Nonlinear and FP64 evaluation contributions to
this discrepancy have not been separated in this experiment.

The script reuses the original reduced QP, adds internal search safety targets,
and relinearizes at failed nonlinear candidates. Every candidate repeats the
original complete initial audit, including the existing 30*(curvature+0.01)
protection. Safety targets do not change any formal threshold or existing guard.

Both the network Euclidean metric and an SPD physical-amplitude metric are
tested. The latter uses the actual full J=dN0/dtheta and H=J.T*J+lambda*I;
relative regularization 1e-6 gives condition number 1000001. Regularization
changes only optimization geometry. There is no low-dimensional shape model.

Thirteen cheap network candidates were checked, below the limit of 30. Eight
passed the original initial audit, and seven improved the current best data
objective. One feasible candidate increased the data objective and was not
selected. Five curvature-protection rejections are retained.

At fixed C2=0.7508880209083632, the best original training loss decreased from
2.2998997586822867 to 2.2820945064243956. Its curvature protection residual is
-0.010062320685960014. These intermediate states are provisional, with no
verified evolved-spectrum claims.

Cheap bounded sigma0 profiling and local C2 feasibility profiling show an
upper boundary increase from 0.7508882958918196 to 0.7701827396067759. The
safe interior candidate is C2=0.7701824575574844; sigma0 remains approximately
80. Its actual original training loss is 2.2998996652703707.

One MC=100000, seed=7, Ymax=10 real dynamic BK candidate passes the existing
protection and improvement checks. Joint spectral loss decreases from
9.0574608402326 to 7.594283289481153. Y10 negative points decrease 375 -> 355
and rises 188 -> 167. Y2/4/6/8 remain protected. The three active ordering losses
improve, with remaining violations. Only this selected candidate receives a
single MC=500000 final check. Its joint loss decreases 9.10809793874455 ->
7.643685764338633, with Y10 negative points 373 -> 353 and rises 183 -> 163.
All existing improvement and protection criteria pass. Negative spectra and
ordering violations remain; this is a partial physical restoration.

There are no real BK backwards or coupling-gradient updates. The historical
BK gradient at C2=0.7170627787883473 is never used. Final-point BK gradients
are explicitly absent. Source gradients remain archived with their old source.
The restored SGD state is retained in full; cheap sequential QP steps do not
pretend to update its momentum. The final accepted joint state advances the
physical update counter once, to iteration 22; provisional cheap steps are not
counted as independent accepted BK updates.

Cheap fitting takes 23.92 seconds; the complete profiled coupling and BK stage
takes 421.40 seconds, including 146.85 seconds for the sole 100k candidate and
245.09 seconds for the sole 500k check. Total effective execution is 445.32
seconds for these two timed phases, excluding code/report work between phases.
The initial standalone linearization and import repair were not separately timed. Another
user training process shares the GPU during these measurements.

```bash
PYTHONPATH=src:.testdeps:scripts python -u scripts/phase4_fit_margin.py --phase cheap
PYTHONPATH=src:.testdeps:scripts python -u scripts/phase4_fit_margin.py --phase coupled
PYTHONPATH=src:.testdeps:scripts python scripts/verify_phase4_fit_margin.py
PYTHONPATH=src:.testdeps:scripts python scripts/report_phase4_fit_margin.py
```

Existing experiments are preserved. Full checkpoints, actual amplitude Jacobian
and replay tensors remain in the canonical formal-run sibling `phase4_fit_margin`.
Portable outputs and hashes are under [results/phase4_fit_margin](results/phase4_fit_margin/RUN_REPORT.md).
The original training loss is evaluated with the original frozen DIS model;
true HERA chi2 is not recomputed. The historical acceptance_gate remains unpassed.
