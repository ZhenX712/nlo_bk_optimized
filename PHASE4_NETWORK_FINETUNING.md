# Experimental phase4: original trained neural initial state + real BK

This experiment starts from solver commit `43064dd`. No solver, CUDA kernel,
integration rule, threshold, or historical `acceptance_gate` is changed.

## Source and unchanged definitions

Source: `/home/a/xie/nlobk_formal/3phase_gamma_flexible/results/gamma1_scalar01_seed_22/phase2_restart_y0_logconcave/phase3/last.pt`.
SHA256: `8ceb9791e8fb2b574b55312e0703c0c236cc39a3bd544b4292d3e75869a8554b`.
This is the completed phase3 handoff, iteration 363. The trained
`positive_adaptive_gamma_v1` network has 15,914 trainable amplitude parameters.
All of these parameters remain trainable; neither the architecture nor its
positive-weight / decreasing-gamma construction is replaced. Both scalars are
frozen: **C2 = 0.6793682990014769**, sigma0 = 80.0000004.

The active original phase3 Stage B objective is correlated chi2/407, evaluated
with its original frozen DIS model and covariance prescription. Its weight is
one. The phase3 physical/PHR/smoothing weights were zero: adding these legacy
terms would change the original training loss. We do not perform true DIS/HERA
recalculation or claim true HERA chi2 preservation.

The original hard initial guards are retained: exact neural gamma in [0,1],
nonincreasing gamma (original tolerance 1e-12), small-r gamma >= 0.5 at r=0.001,
the original boundary identity and quadrature checks, N monotonicity, initial
spectral positivity over the formal grid, strict decrease over the original
closed k=[0.1,100] window with normalized margin 1e-4, and nonpositive
log-spectrum curvature on the original 501-node grid. The original optimizer's
curvature search buffer 0.01 and scaling 30, input-domain screening and chi2
ceiling 2.2999 are also retained. The Y0 transform reuses the original
reference-subtracted Filon implementation; it is not replaced by another
initial constraint definition.

The source already fails the separate old NC<2 / charm<3 data-quality targets
(2.1003620 / 3.0554535). This is a pre-existing limitation, not a passed physical
condition. Its initial physical and spectral guards do pass.

## Direct differentiable integration

`scripts/phase4_network_finetuning.py` feeds `problem.model(r)` directly into
`DifferentiableBKSpectralLoss(..., backward_mode="stage_cache")`. It runs one
real adaptive FP64 BK evolution to Y=10, MC=100000, seed=7, with only
Y=(2,4,6,8,10) transformed and penalized. The existing formal plan, floor,
strict-decrease margin, normalization and focused penalty are reused.

Each gradient evaluation uses exactly one combined
`(original_loss + weight * BK_loss).backward()`. An additional cheap
`autograd.grad(original_loss, network_parameters)` measures the data-gradient
scale; it does not enter the BK solver. The saved N0 cotangent is also chained
through the network to record the BK-only parameter gradient without repeating
the BK adjoint. These two diagnostics are not additional BK backwards.

After initial scale calibration, the BK weight is fixed at
**0.004889322845464023**, making the initial unprojected parameter-gradient L2
norms equal. Original/BK gradient norms are 34.57205626 / 7070.929320. Their
cosine is -0.99955213. Every one of the 15,914 amplitude parameter components
has a finite, nonzero BK gradient at the source.

Candidates update the original network using SGD with momentum plus its
original reduced-QP parameter projection and nonlinear guards. No independent
free-grid N0 optimization is substituted. Rejection restores **both** the
entire model state and optimizer state, including momentum. Initial guards run
before an expensive BK candidate evaluation. Candidate acceptance requires
actual fresh dynamic BK and combined-loss decrease and protects all five
targets' per-rapidity focused losses and violation counts. Such acceptance
remains experimental and does not imply the historical gradient gate passed.

## Initial actual measurement

Original loss: **2.173108558482261**. BK positivity / strict-decrease / total:
14.0587337102 / 7.5373124450 / **21.5960461552**.

| Y | Negative / below floor | Rising | Strict-decrease violations | Exact flat |
|---|---:|---:|---:|---:|
| 2 | 0 | 0 | 0 | 0 |
| 4 | 0 | 0 | 0 | 0 |
| 6 | 0 | 0 | 0 | 0 |
| 8 | 428 | 259 | 259 | 0 |
| 10 | 592 | 399 | 399 | 0 |

First real forward/backward: BK forward 98.359 s; five Filon slices 0.0095 s;
loss 0.0225 s; combined backward 113.029 s; total 211.441 s;
peak allocated 4.394 GB. One BK backward entry was observed.

## Execution and files

Canonical local output is the sibling **phase4** directory under the source
`phase2_restart_y0_logconcave/`. Phase3 is never modified. It contains source
checkpoint/hash, baseline and candidate states, spectra at the five targets,
complete parameter gradients, initial audits, replay, decisions and network
checkpoints. Portable outputs are mirrored under
`results/phase4_network_finetuning/`; large replay/checkpoint files remain local.

Environment (from this checkout):

```bash
export PATH=/home/a/xie/nlo-bk/nlo_bk_cluster_clean/.venv/bin:$PATH
export PYTHONPATH=src:.testdeps:scripts
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export TORCH_CUDA_ARCH_LIST=12.0 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -u scripts/phase4_network_finetuning.py
python -u scripts/phase4_network_finetuning.py --continue-updates --updates 3
```

The first command refuses to overwrite an existing calibration. The second
starts only from its recorded calibrated state. Every accepted update is saved
independently. An interrupted update loop is retained as interrupted; it must
not be restarted over its existing candidate paths. No claim of accepted
updates or high-budget validation is made until corresponding result files
exist.

## Three actual neural parameter updates (100000 / seed7)

All three first-trial proposals were accepted experimentally, with no rejected
or interrupted update in this run. Every proposal passed the unchanged initial
guards before its dynamic BK evaluation. The original C2 and sigma0 are
bitwise fixed. The BK weight remains fixed after the initial calibration.

| Update | Original loss | BK loss | Positivity loss | Strict-decrease loss | Rising Y8 | Rising Y10 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 2.1731085585 | 21.5960461552 | 14.0587337102 | 7.5373124450 | 259 | 399 |
| 1 | 2.1754553128 | 20.9268884106 | 13.7544898787 | 7.1723985318 | 243 | 395 |
| 2 | 2.1766840648 | 20.5922969275 | 13.6014734811 | 6.9908234465 | 233 | 393 |
| 3 | 2.1774921906 | 20.3730791610 | 13.5001449996 | 6.8729341614 | 228 | 391 |

BK loss decreased **5.6629%**, strict-decrease loss **8.8145%**. Negative/floor
point counts changed Y8: **428 -> 395**, Y10: **592 -> 584**. The other three
targets remain positive and strictly decreasing. Every target has zero exact
flat intervals and zero nonrising insufficient-margin intervals, before and
after; this input therefore does not demonstrate repair of pre-existing flats.
Y8/Y10 still fail positivity and strict decrease. No full spectral pass is claimed.

The original chi2 loss increases **0.2017%**, while every weighted combined
loss decreases and the original hard ceiling remains satisfied. This is a
measured trade-off, not evidence of preserving true HERA chi2. No true HERA
recalculation was performed, as requested.

Final initial residual maxima (with original search buffer/scaling) are:
positivity -0.7240499516; strict decrease -0.4734087149; curvature
-0.00487658245; small-r gamma lower bound -0.4625863309. Original initial
structure, decreasing-gamma, input-domain and boundary checks all pass.

| Gradient evaluation | New BK forward s | Combined backward s | Peak allocated GB |
|---|---:|---:|---:|
| Initial scale calibration | 98.359 | 113.029 | 4.394 |
| Update 1 parent | 98.467 | 112.992 | 4.394 |
| Update 2 parent | 0 (accepted graph reused) | 113.143 | 4.403 |
| Update 3 parent | 0 (accepted graph reused) | 113.122 | 4.405 |

Each candidate then needs one new dynamic forward (98.326 / 98.241 / 98.304 s).
Five-slice Filon takes about 0.009 s and loss about 0.001 s
after warmup. One BK backward entry was observed in every evaluation. Initial
checks take about 0.06 s and the first projection 0.35 s. The stored
`bk_forward_s` in a reused output is its **previous** candidate-forward timing;
it must not be added again to the current iteration. `benchmark.csv` separates
new forward work from reused graphs. Complete update time also includes its
new candidate forward, guards, projection and artifact I/O.

Raw decision records from the executed driver name the **weighted** prediction
`predicted_BK_decrease`. Their actual BK decrease is unweighted; divide that
prediction by the saved weight before comparing. The current driver records
unweighted and weighted predictions separately. The exact executed drivers
are retained as local snapshots; no old numerical result is rewritten.

Unit checks: **2 passed** (full model/optimizer momentum rollback and protection
of all five targets). Production gradient acceptance remains unpassed and
unchanged; this experiment does not rerun that separate gate.

## Final 500000-point check (one fresh forward, seed7)

The final accepted network was evaluated once at MC=500000, seed7, Ymax=10,
using the same five target spectra and physical definitions. Dynamic BK forward
took **222.315 s**. Final positivity / strict-decrease / total losses:
13.5743945750 / 6.6551279839 / **20.2295225590**.

| Y | Negative / floor violations | Rising / strict violations | Exact flat |
|---|---:|---:|---:|
| 2 | 0 | 0 | 0 |
| 4 | 0 | 0 | 0 |
| 6 | 0 | 0 | 0 |
| 8 | 380 | 206 | 0 |
| 10 | 588 | 395 | 0 |

The final high-budget result still contains negative and rising Y8/Y10
spectra. Loss values at different MC budgets must not be interpreted as a
paired optimization decrease. This experiment does not establish multi-seed
robustness, full spectral feasibility, or production gradient acceptance.

The terminal 100000-point evaluation saves the final parameter gradients
without another optimizer update. Its repeated final forward gives exactly
the saved final loss 20.37307916103864. The source and final scalar tensors are
bitwise identical; all 15,914 amplitude parameter components (all 45 tensors)
changed. Total neural parameter displacement L2 is 0.00185478485. Total native
N0 displacement L2 / maximum is 0.00105747115 / 0.000198205037.
The final original 12001-point neural structure/gamma check also passes;
gamma_max=0.9784741199 and maximum dgamma/dlogr=-2.3540e-48.

The five spectra and normalized strict-decrease violations are plotted in
[`spectra_before_after.png`](results/phase4_network_finetuning/spectra_before_after.png).

To record the terminal gradient after a completed run:

```bash
python -u scripts/phase4_network_finetuning.py --final-gradient
```

This refuses to overwrite an existing terminal record. Its additional
100000-point forward/backward is a terminal measurement, not a fourth update
or a second 500000-point validation. Raw gradients, timings and full checkpoint
locations are listed in the result directory.

Terminal gradient measurement completed successfully: BK-only parameter
gradient norm **6661.523661**, original gradient norm **37.076261**, combined
norm **4.640394**; all 15,914 BK components are finite and nonzero. The
independent N0-cotangent-to-network chain agrees with the combined-gradient
decomposition to L2 **3.10e-12**. This checks the network connection, not the
unpassed historical BK directional-derivative gate. Terminal forward/backward
took 98.166 / 113.014 s, peak allocated 4.394 GB, with no optimizer step.

For a high-budget reference, the original source already has a 500000/seed7
production trajectory. Its N0 matches the current baseline within 1.11e-16
and C2 is identical. Re-transforming only the five selected states with the
current formal Filon gives:

| 500000/seed7 | Archived before | Fresh final |
|---|---:|---:|
| BK loss | 21.4462071648 | 20.2295225590 |
| Y8 rising / strict violations | 238 | 206 |
| Y10 rising / strict violations | 403 | 395 |
| Y8 negative / floor points | 415 | 380 |
| Y10 negative / floor points | 597 | 588 |

The source archive uses an older production solver revision. This comparison
is explicitly a historical reference, **not** a new paired high-budget
forward test or a new gradient acceptance. The fresh final high-budget run
still fails Y8/Y10 feasibility. No second 500000-point evolution was run.

Canonical complete final checkpoint:
`/home/a/xie/nlobk_formal/3phase_gamma_flexible/results/gamma1_scalar01_seed_22/phase2_restart_y0_logconcave/phase4/final.pt`.
It includes the actual trained network, unchanged original config, optimizer
momentum, final gradients, N0, five spectra and initial physical checks.
`last.pt` and every accepted per-proposal checkpoint are also retained.
`artifact_manifest.json` contains SHA256 hashes of all 72 local artifacts.
The portable mirror stores executed `.py` snapshots as `.py.snapshot.txt`
without changing their contents or hashes. The experimental driver and tests
are the only new executable source files; the solver is unchanged.
