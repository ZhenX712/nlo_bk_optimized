# Experimental six-rapidity Phase4 from phase2

Source: the actual `phase2/last.pt` (iteration 28) under
`gamma1_scalar01_seed_22/phase2_restart_y0_logconcave`. Its neural state equals
`best.pt`; all 15914 parameters are restored. This branch does not resume
the historical iteration 27 initial state.

User requirements: positivity and strict decrease at Y=0,2,4,6,8,10, plus
the confirmed experimental ordering pairs 0->2, 2->4 and 0->4 in k=[2,11] GeV.
Natural crossings outside this window are preserved. Already satisfied
additional ordering families remain protected; unrequested pairs are audited.

**The user explicitly removed the phase3 extra spectral-curvature condition.**
It is absent from the current loss, QP and candidate acceptance. The original
gamma architecture, gamma cap/nonincrease, small-r, N0 monotonicity, Y0
positivity, previously satisfied Y0 strict decrease, original input domain,
original data-quality limits and fitting cap 2.2999 are retained. Source files
and the complete original optimizer/L-BFGS archive are preserved. Old curvature
pairs are not reused for a different objective and parameter chart.

One real evolution reaches Y=10. Only the six selected spectra enter the
restoration objective: the five evolved slices and differentiable initial
Filon spectrum. All use the same original formal plan, floor 1e-12, strict
margin 1e-4 and normalization. Fixed per-family starting scales balance the
focused penalties; they do not change any physical residual or threshold.
The three ordering terms retain max+Top32 plus full-window mean square.

The first native forward/backward completed before the curvature-removal
instruction. That old result is retained. The separable cheap curvature VJP
was subtracted using initial-state PyTorch autograd at exactly the same neural
state and C2, without another native BK forward/backward. Corrected starting
loss is 14.344242301506918; corrected neural spectral-gradient norm is
787.6727691807982. New runs produce this no-extra-curvature objective directly.

The batch uses FP64, 571 radial nodes, 8002 momenta, MC=100000, seed=7,
stage_cache and exact-zero skipping. C2 stays 1.1043356524825916. Sigma0 uses
cheap bounded original-loss profiling. Accepted stage graphs are reused for
the next combined backward. No production solver, kernel, UV cut, integral
definition or historical acceptance_gate is changed.

Three primary-budget neural updates are accepted. Objective decreases
14.344242301506918 -> 13.60672085768491 -> 12.513797555678991 ->
10.900007295576284. Original frozen-model loss decreases
1.8766076828977583 -> 1.7664362901873842. Complete before/after target metrics,
the final high-budget check and all actual costs are in
[the measured report](results/phase4_from_phase2/RUN_REPORT.md).

Smoothness uses the existing positive-only local effective-slope anomaly and
independently confirmed support/error envelopes. It does not impose a power
law or a blanket curvature condition. `configure_smoothness` reuses the
existing certified-smoothness loss. This new initial state has no complete
six-rapidity convergence certificate yet, so uncertified smoothing is not
trained and smoothness is not declared passed. Positivity, strict decrease and
sorting restoration remain incomplete where measured violations remain.

```bash
export PYTHONPATH=src:.testdeps:scripts
python scripts/phase2_spectral_restoration.py --phase audit
python scripts/phase2_spectral_restoration.py --phase baseline
python scripts/phase2_spectral_restoration.py --phase train --updates 3
python scripts/verify_phase2_spectral_restoration.py
python scripts/report_phase2_spectral_restoration.py
```

Use a new output directory to reproduce; existing experiments are protected.
The `remove-extra-curvature` phase applies only to the legacy in-progress
baseline in this archive. Raw native replay/checkpoint tensors stay in the
canonical `phase4_from_phase2` sibling directory; portable results and hashes
are committed. True HERA chi2 and historical strict gradient acceptance are
not re-evaluated or represented as passed.

The final MC=500000 / seed=7 comparison passed the same improvement and
protection checks: loss 14.382869906091143 -> 10.888557582273377. By Y=2/4/6/8/10,
negative counts change 648/983/1690/1545/1193 -> 560/630/1638/1499/1107.
Y0 retains zero negative and strict-decrease violations. Sigma0 ends at
91.1557258108563; NC/charm model scores 1.6835117629525207/2.7722305560037936
remain within the source limits. The batch ends at iteration 31 in this
independent branch, with positivity/strict/sorting restoration still incomplete.
