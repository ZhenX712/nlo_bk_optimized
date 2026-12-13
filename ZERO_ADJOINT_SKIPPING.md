# Exact-zero checkpoint adjoint skipping

Experimental continuation of 0ca4fed. Only the checkpoint backward in
`src/nlo_torch/bk/differentiable.py` changes. Production forward, adaptive RK,
CUDA physics/VJP kernels, UV cuts, integrals, spectral thresholds and historical
acceptance_gate are unchanged.

## Rule and gradient accumulation

Every checkpoint receives the **actual total output cotangent** from PyTorch:
future-state adjoints and all direct Loss contributions at that output have
already been accumulated. Output clipping, where present, remains part of the
original graph. For a step T, its contribution is `(dT/dN)^T seed` and
`(dT/dlogC2)^T seed`. If `torch.count_nonzero(seed) == 0`, these contributions
are zero. Return correctly shaped FP64 state/coupling zeros for requested
inputs, and None for nondifferentiable/unrequested arguments.

The early return occurs before RK-stage recomputation, spline construction and
K1/shared K2-Kf forward/VJP calls. It does **not** break the reverse sweep:
PyTorch can inject an earlier direct spectral gradient and resume nonzero
propagation there. No rapidity, loss-value or near-zero threshold is used.
Negative zero counts as zero; the smallest FP64 subnormal, NaN and Inf do not.
The existing first-derivative-only contract is retained.

`DifferentiableBKSpectralLoss` is unchanged: one full adaptive trajectory to
Y=10, all five target spectra and all five sets of focused positivity/strict
Loss at Y=2,4,6,8,10. There is no permanent tail removal. A nonzero Y=6 or Y=10
seed automatically extends the reverse computation.

## Diagnostic protocol

`scripts/benchmark_zero_adjoint.py` uses one actual step13 initial state,
571 r nodes, 8002 k nodes, MC100000/seed7, fixed C2=0.77971565338098747.
It computes one fresh forward and uses the **same retained graph** for both
reverse sweeps. The reference only disables the zero predicate through a
serial diagnostic patch, recovering the old complete backward body. Geometry,
Sobol points, importance grids, accepted steps, Loss active sets and spectra
therefore match exactly. The default production predicate remains enabled.
No spectral or physics implementation is substituted.

Counters patch the native Python entry points only during measurement. K2 and
Kf use one joint native VJP entry point; counts are entry-point invocations,
not the number of low-level CUDA launches inside an entry point. RHS/stage
recomputation counts are reported separately from reverse checkpoints.

Peak memory is PyTorch allocated/reserved memory, including the static Filon
plan; CUDA context/driver allocations are excluded. Reference backward retains
the outer graph for the comparison, whereas the optimized sweep releases it.
The same forward time is used in both complete Loss-cycle comparisons. This
avoids five separate forwards, two separate sampling adaptations or a second
full forward solely to construct the comparison graph.

Results are saved under `results/zero_adjoint_skipping/`. Only one protected
physical-amplitude metric B update is then attempted, with the existing initial
constraints/QP/continuous-gamma audit. Existing same-input separating probes are
reused. Its actual fresh dynamic forward must lower combined Loss and preserve
previously feasible target slices. No HERA, Gauss, multi-seed, high-budget sweep,
radial ablation or historical gradient gate is run.

## Unit cotangent coverage and roundoff

`tests/test_zero_adjoint.py` uses explicitly labelled unit cotangents through
one real CUDA trajectory (17 r nodes, MC32, adaptive Ymax=10). It compares full
N0, logC2 and all FP64 neural-network parameter gradients for only Y=2, only
Y=6, only Y=10, several simultaneous rapidities, all five targets, all zero,
and exact cancellation of a later direct term. All-zero cases must call zero
CUDA VJPs; no-skip cases must retain every checkpoint. Tests also check signed
zero, smallest subnormal, nonfinite cotangents and a coupling-only direct term.

An initial bit-for-bit CUDA comparison failed at about 1e-13. This is retained
in `cotangent_tests_exact_equality_failure.log`. The existing native VJPs use
FP64 atomicAdd (K1/K2-Kf vjp.cuh and vjp_reduce64.cuh): even two complete
backwards, or Y=10 where neither variant skips anything, differ at this scale.
The tests therefore separately report full-vs-full native variation and use
FP64 agreement tolerances rtol=1e-11, atol=1e-12 for these small CUDA cases.
This tolerance is only a comparison criterion; it is **never** used to decide
whether an adjoint is zero. The historical acceptance_gate is untouched.
A deterministic CPU linear-RHS unit test gives exactly equal gradients and
checks that earlier direct losses and independent coupling terms survive.

The startup budget-binding assertion initially caught the archived default
MC500000 before any BK forward. This failed startup is retained; the benchmark
explicitly sets MC100000. No failed or incomplete computation is counted as
successful performance or optimization evidence.

## Stage retention diagnostic

After the successful main comparison/update, a single accepted checkpoint is
measured with the original four-RHS recomputation versus an ordinary retained
stage graph. Both use the same 571 nodes, 100000 prepared samples, first h and
FP64 physics. Forward values and gradients are checked. Saved storage aliases
are counted once; live allocated-memory differences are measured separately.
The marginal storage is linearly extrapolated over the 57 checkpoints and
compared with actual CUDA free memory. This is a memory estimate and a local
benchmark, not a new stage-caching adjoint or a full-trajectory speed claim.

## Reproduction

```bash
export PATH=/home/a/xie/nlo-bk/nlo_bk_cluster_clean/.venv/bin:$PATH
export PYTHONPATH=src:.testdeps:scripts
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TORCH_CUDA_ARCH_LIST=12.0
python -m pytest tests/test_zero_adjoint.py -q -s
python -u scripts/benchmark_zero_adjoint.py
```

The benchmark refuses to overwrite a completed baseline. Use `--output` for a
new independent result directory. Native diagnostic patches are serial, scoped
and restored on exceptions; they are not part of the training interface.

## Limits

Sparse Loss support determines the benefit. A nonzero cotangent at Y=10 may
require all checkpoints; each exact-zero check then adds a scalar reduction and
host synchronization. No timing advantage is promised for dense adjoints.
All earlier direct gradients remain connected; there is no rapidity truncation.
Only checkpointed discrete first derivatives are optimized. The existing
non-checkpointed path and CUDA kernels are unchanged. Atomic reduction roundoff
and nondifferentiable adaptive/UV/Loss active-set decisions remain as before.
This does not complete historical production gradient or full-spectrum physics
acceptance, and no formal end-to-end neural training is started.


## Actual 571-node result

The old trajectory and five spectra were reproduced exactly (maximum forward
error zero). Both sweeps used that one graph and all 57 accepted checkpoints.

| Measurement | Original complete reverse | Exact-zero skip |
|---|---:|---:|
| Reverse checkpoints visited | 57 | 57 |
| Checkpoints actually recomputed | 57 | 17 |
| Checkpoints skipped | 0 | 40 |
| RHS / RK-stage recomputations | 228 | 68 |
| K1 native VJP calls | 228 | 68 |
| Joint K2/Kf native VJP calls | 228 | 68 |
| BK backward seconds | 209.268164 | 65.116476 |
| Combined backward seconds | 209.330267 | 65.147569 |
| Loss forward + combined backward seconds | 323.567044 | 179.384347 |
| Peak allocated GB | 3.188743 | 3.183999 |
| Peak reserved GB | 3.204448 | 3.204448 |

BK backward speedup: **3.2138x**. Full spectral Loss-cycle
speedup: **1.8038x**, excluding static setup, QP, I/O and initial
audits. The common measured forward was 114.073727 s BK,
0.139733 s Filon and 0.023317 s Loss
(first-call costs included). Memory is nearly unchanged; computation is saved.
Initial-QP geometry is built after this paired measurement, so these absolute
peaks should not be compared directly with earlier runs that already held it.

| Gradient space | Maximum absolute difference | Relative L2 difference |
|---|---:|---:|
| Complete N0, 571 nodes | 4.547473508865e-11 | 1.832795021051e-15 |
| Anchored logits, including 566 free nodes | 1.170619157165e-12 | 1.819088697235e-14 |

Complete paired arrays are in `gradients.npz`. This is FP64 numerical agreement,
not byte equality. Current complete-versus-archived complete backward, with an
exactly reproduced forward, differed by 1.60526e-10 maximum and 2.25728e-14
relative L2 (`native_roundoff_context.json`), without running an extra full
backward. Small-test complete-versus-complete variation is also recorded.
The main paired agreement check uses rtol=1e-11, atol=1e-11; observed normwise
errors are much smaller. The zero predicate has no tolerance.

## One actual protected update

The optimized gradient was passed to the existing physical-amplitude metric B
QP (566 dimensions, regularizer 0.001, radius 2e-5). Previously established
same-input gamma-extremum probes were reused, with no extra initial screening.

| Metric | Before | After |
|---|---:|---:|
| Five-target total Loss | 7.395447507111 | 7.319861490556 |
| Positivity Loss | 0.014450392504 | 0.013742098156 |
| Strict-decrease Loss | 7.380997114607 | 7.306119392399 |
| Y=2 negative / floor points | 139 | 138 |
| Y=2 rising / strict intervals | 362 | 361 |

Prediction with original gradient: 0.0748754705635296; prediction with
skipping gradient: 0.0748754705635297. Actual dynamic decrease:
**0.075586016555**, rho=1.00948970. Actual absolute Delta N0 L2
was 1.428952689966e-05, maximum 4.070366340293e-06. Fixed boundaries,
initial Filon/physics constraints and continuous gamma' audit passed unchanged.
Y=4,6,8,10 retained zero negative, floor, rising, exact-flat and strict violations.
This is one accepted experimental improvement, with Y=2 still infeasible.
No independent Gauss or multi-budget acceptance is claimed for this round.

QP/initial guards took 17.043066 s; the fresh candidate
BK forward took 113.926626 s. The component-sum
rolling update cost (measured optimized backward + subsequent QP/guards/candidate
forward) was 196.127509 s. A second baseline optimization
update was not run; the 1.80x headline comparison is the identically configured
Loss forward/backward cycle, not an unmeasured end-to-end QP optimizer speedup.

## Measured memory-for-speed feasibility

| One-checkpoint mode | Forward s | Backward s | Extra live forward bytes | Unique saved storages |
|---|---:|---:|---:|---:|
| Checkpoint recomputation | 1.569718 | 3.834946 | 4608 | 4 |
| Retain stage graph | 1.566742 | 2.260903 | 406016 | 122 |

Forward results matched exactly; maximum gradient difference was
1.443290e-15. Marginal live storage was
**401408 bytes/checkpoint** (0.401 MB),
or **22.880 MB** linearly estimated
for 57 checkpoints. Measured CUDA free memory was 9.746 GB.
Static prepared geometry is shared and is not multiplied by the stage count.
GPU capacity therefore appears ample for further selective stage retention.
The local backward gain is 1.696x; no full-trajectory
caching speedup or deployment is asserted. CPU graph overhead, rejected-trial
lifetimes, adaptive control and retention policy still need their own validation.
No new caching adjoint was implemented.


Final targeted suite: **24 passed in 25.43 s** (`tests.log`), comprising ten new
zero-adjoint tests and fourteen existing spectral-layer/refiner regressions.
Seven CUDA unit-cotangent scenarios are summarized in `unit_cotangents.json`.
The historical production gradient suite was not run or altered.
