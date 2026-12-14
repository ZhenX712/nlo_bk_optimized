# Accepted RK stage caching

Experimental continuation of de518af. The default remains `backward_mode="checkpoint"`
(the existing exact-zero-skipping recomputation adjoint). The opt-in
`backward_mode="stage_cache"` retains the accepted local stage graphs and calls
the same analytic CUDA VJPs without replaying RHS forward in backward. Both
modes retain all five spectral targets Y=2,4,6,8,10 and strict zero-adjoint skipping.
No kernel, integral, UV cut, boundary, formal threshold or acceptance_gate changes.

```python
constraint = DifferentiableBKSpectralLoss(
    r, k, bk_config, plan=formal_filon_plan,
    backward_mode="stage_cache", seed=7,
)
result = constraint(N0)               # FP64 NN output, all five target spectra
result.total_loss.backward()          # one combined reverse pass

# Low-level solver also supports a trainable FP64 scalar log(C2):
from nlo_torch.spectral_refiner.api import fp64_sampling_scope
with fp64_sampling_scope():
    flow = solve_bk_differentiable(
        r, N0, bk_config, maxy=10, seed=7, method="adaptive",
        log_c2=learnable_log_c2, backward_mode="stage_cache",
    )
```

`SpectralRefiner.evaluate(..., backward_mode="stage_cache")` exposes the same
choice. The lightweight spectral layer continues its fixed-C2 contract; learned
log(C2) is tested through the solver. No joint C2 optimization was performed.
`checkpoint_steps=False` is the unchanged legacy raw-graph path; it cannot be
combined with the new custom stage-cache adjoint.

## Accepted-only graph ownership

Fresh adaptive RK2 still evaluates the original five derivatives in the same
order. The first derivative is shared; the full-step error-estimation RHS is
computed under no_grad. Only the four RHS used by the accepted two half-steps
have a differentiable local graph. The acceptance ratio and step controller are
unchanged and remain nondifferentiated. A rejected trial immediately releases
its local graph before continuing; its full-error graph was never created.

Each accepted graph has detached local state/coupling leaves. A custom outer
Function links its VJP to the actual previous state and original log(C2), keeping
all stages and direct output losses connected. The output uses a distinct detached
Tensor wrapper so the inner graph's grad_fn is not overwritten. The cache's only
owner is save_for_backward, not Python context attributes. Inner VJPs retain the
local graph to support repeated first-order outer VJPs; when the outer graph is
released, its saved tensors and inner graph are released, including skipped
zero-adjoint frames. No private autograd keep-graph API is required.

The backward zero predicate is the existing exact count_nonzero test. It receives
the actual accumulated cotangent, including direct spectral terms at that state.
A zero returns correctly shaped zeros; a nonzero calls the cached graph's
autograd.grad and the original native coefficient VJPs. Earlier nonzero direct
terms can resume propagation after a zero tail. No rapidity-based pruning or
near-zero threshold is used.

## Gradient and lifetime tests

`tests/test_stage_cache.py` checks actual FP64 CUDA fresh/replay parity, full N0
gradients, all NN parameter tensors and learned log(C2), including NF4 with active
running coupling. Sparse Y2, dense Y10, all-five and zero cotangents are exercised.
A saved-tensor-hook lifetime test verifies that rejected graph tokens are gone
after forward; only accepted trial IDs remain. Both skipped and evaluated backward
release every accepted graph. The error-only RHS is no_grad on every trial. A
deterministic CPU fixed-step test checks the coupling-only scalar path.

An initial lifetime assertion accidentally counted the initial clamp token
(trial ID -1) as a cached trial. Its failure is preserved; the corrected test
counts trial IDs and additionally checks that all tokens, including the clamp,
are gone after backward. This was a test-accounting correction.

NF4 coarse-grid comparisons exceeded an initial 1e-12 componentwise absolute
criterion. The retained diagnostic shows repeat checkpoint VJPs differing by
4.333e-12 and repeat cached VJPs by 4.513e-12, while cross-mode difference was
1.255e-12 (relative L2 1.720e-13). All four single-step RHS inputs and the output
matched exactly; single-step N0 gradient difference was 2.22e-16 and log(C2)
difference zero. Existing FP64 atomic reduction variability is therefore reported
explicitly. Small CUDA unit comparisons use rtol=1e-11 and atol=1e-11. On the 571-node
control, the pre-cache original/zero-skip pair also failed this componentwise
criterion (21 components), despite relative L2 error 1.150e-13 and relative
infinity-norm error 3.986e-14. This failed check and every gradient component
remain saved. The benchmark therefore reports componentwise mismatches explicitly
and separately checks L2 and infinity-norm errors against 1e-11*max(1,reference
norm). It does not claim the failed componentwise criterion passed. No gradient
is clipped, truncated or altered. These comparison diagnostics do not change
the exact-zero predicate or historical formal/gradient acceptance criteria.
Failed attempts and raw diagnostic arrays are retained in results/rk_stage_caching.

## Actual benchmark protocol

`scripts/benchmark_stage_cache.py` uses the same physical step13 N0, 571 radial
nodes, 8002 formal momentum nodes, MC100000, seed7, adaptive Ymax=10, fixed
C2=0.77971565338098747. A fixed-anchor FP64 MLP reproduces that N0 exactly, so
its genuine parameter VJPs can be compared without introducing another initial
state or training a network. Solver N0 gradients still cover the complete grid.
The one optimization update uses all 566 free initial-grid variables.

Three modes are compared: diagnostic original backward with skipping disabled;
checkpoint recomputation with exact-zero skipping; stage cache with exact-zero
skipping. The first two use one retained forward graph. Cache has its own fresh
adaptive forward, whose entire trajectory, five spectra, accepted steps and
importance-grid fingerprints must match. A separate full-grid stage-cache replay
checks values and gradients with the exact baseline plan. Its replay forward timing
is reported separately, never used to inflate fresh-production iteration gains.

The real five-target Loss on this input has support only at Y2. To exercise Y10
without fabricating physical violations, the dense benchmark is an explicitly
labelled normalized cotangent through the actual Y10 Filon spectrum. It is not a
physical restoration Loss and is never used for optimization. All five real
constraints are still computed on every forward. The one actual update uses
only the unchanged real five-target focused Loss.

All modes record full N0/NN gradient arrays, native VJP entry-point counts, RHS
forward/recomputation counts, wall time and measured peak allocated/reserved GPU
memory. Static Filon resources are shared. Each mode's graph is released before
the next mode; the reference replay is moved to CPU to avoid charging duplicate
GPU geometry to caching. Retained-graph benchmarking preserves both sparse and
dense test availability; ordinary single-loss training can release zero frames
earlier. Timing includes synchronization; static setup, I/O and QP are separate.

## Reproduction and limits

```bash
export PATH=/home/a/xie/nlo-bk/nlo_bk_cluster_clean/.venv/bin:$PATH
export PYTHONPATH=src:.testdeps:scripts
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TORCH_CUDA_ARCH_LIST=12.0
python -m pytest tests/test_stage_cache.py -q
python -u scripts/benchmark_stage_cache.py
```

Results go to `results/rk_stage_caching/`; use --output for a new independent
directory. Caches are live first-order autograd graphs, not serializable replay
artifacts. Only the existing samples/grids/steps replay is saved. No double
backward or differentiation of adaptive/UV/Loss branch choices is added. A
retained outer graph intentionally retains its caches for later VJPs. No HERA,
long-rapidity multi-seed audit, radial analysis, initial-state screening or
historical full acceptance run is performed. The production gate remains
unchanged and unpassed.


Benchmark recovery: a componentwise assertion stopped execution before cache was
measured. Its completed original and zero-skip Y2 backward arrays/timings were
reused. Recovery reconstructed the graph using the exact saved replay; numerical
trajectory/spectrum parity is checked, and reconstruction time is logged separately
from fresh iteration timings. One recovery initially compared integer epoch keys
with JSON string keys; this logging-only check was corrected by JSON normalization.
All failure logs are preserved. No completed main-budget backward was repeated.


## Measured three-mode comparison

RTX 5080, same real N0, 571/8002 nodes, MC100000/seed7, FP64.

| Case | Mode | BK backward s | Loss forward/backward s | Peak allocated GB | Reverse executed/skipped | Backward RHS | K1 / joint K2-Kf VJPs |
|---|---|---:|---:|---:|---:|---:|---:|
| Y2 real five-target Loss | original | 209.147 | 322.966 | 3.188842 | 57/0 | 228 | 228/228 |
| Y2 real five-target Loss | zero_skip | 65.028 | 178.816 | 3.188842 | 17/40 | 68 | 68/68 |
| Y2 real five-target Loss | stage_cache | 38.404 | 152.335 | 3.206160 | 17/40 | 0 | 68/68 |
| Y10 unit spectral cotangent | original | 218.227 | 332.026 | 3.188842 | 57/0 | 228 | 228/228 |
| Y10 unit spectral cotangent | zero_skip | 217.928 | 331.715 | 3.185248 | 57/0 | 228 | 228/228 |
| Y10 unit spectral cotangent | stage_cache | 128.667 | 242.590 | 3.206160 | 57/0 | 0 | 228/228 |

Fresh BK forward: checkpoint 113.659 s; stage cache 113.884 s. Both made **290 RHS calls** (58 trials), with exactly 57 accepted steps and one rejection. Cache built 232 differentiable RHS evaluations but retained exactly **57 accepted frames**. No RHS was re-executed in cache backward; all original analytic native VJPs remain.

| Increment from exact-zero recomputation to stage cache | BK backward speedup | Full Loss-cycle speedup |
|---|---:|---:|
| Y2_real_five_target_loss | 1.6933x | 1.1738x |
| Y10_unit_spectral_cotangent | 1.6937x | 1.3674x |

The measured gain is meaningful, so the optional cache implementation is retained. The default is still checkpoint mode. Cycle timing is fresh BK + five-slice Filon + Loss + combined backward; static setup, I/O, graph-recovery work and QP are excluded. Replayed forward timings are not used in this table. Peak is the maximum observed fresh-forward/backward allocated memory; reserved memory and raw timings are in comparison.json. The extra full-cycle peak is about 21–22 MB relative to zero-skip, consistent with the prior memory estimate.

## Full gradient agreement and unresolved pointwise diagnostic

| Cache versus original | N0 maximum absolute error | N0 relative L2 | NN max absolute error | Largest NN-parameter relative L2 | N0 pointwise mismatches |
|---|---:|---:|---:|---:|---:|
| Y2_real_five_target_loss | 2.044089342235e-10 | 3.004015820559e-14 | 2.682021271738e-13 | 2.488085144387e-12 | 1 |
| Y10_unit_spectral_cotangent | 2.910383045673e-11 | 2.773749772603e-16 | 2.775557561563e-17 | 3.772365742818e-16 | 0 |

Complete paired N0 and all four NN parameter tensors are saved in the *_gradient.npz files. Both fresh modes reproduced the trajectory, spectra, accepted steps and importance-grid hashes exactly. **The strict fixed componentwise diagnostic is not fully passed for the Y2 comparison**: it already failed for original versus zero-skip (21 nodes), and one node fails for original versus cache. All errors remain in the files; only normwise numerical agreement is asserted. No historical strict gradient acceptance is claimed. This is existing-reference FP64 reduction variability, supported by native repeat controls and identical single-step inputs/outputs, not a reason to clip or replace any gradient.

Full-grid fixed replay also reproduced trajectory and five spectra exactly. Cache replay backward had zero RHS forward calls, N0 maximum difference 1.291482476518e-10 and relative L2 1.770007675138e-14 versus fresh cache. Its forward took 89.215 s because no adaptive error trials were performed; that faster forward is excluded from the fresh-production speedup.

## One real update and final tests

The one metric-B full-grid update lowered the unchanged five-target Loss from **7.395447507111 to 7.319861486048**. Predicted decrease 0.074875470564, actual 0.075586021062, rho=1.00948976. Y2 negative/floor points decreased 139→138 and rising/strict intervals 362→361. Y4/6/8/10 retained zero violations. Exact boundaries, initial full-k spectrum, N monotonicity, gamma cap/nonincrease and small-r guards passed. Continuous gamma-prime maximum remained 1.090414856378e-13, with threshold 1e-12 unchanged.

Actual Delta N0 L2=1.428952689966e-05; QP took 16.992 s; QP+guards+fresh candidate forward took 130.405 s. This is one experimental accepted update, not full positivity restoration, an HERA-retention claim or multi-budget certification.

**32 targeted tests passed in 37.84 s**, including accepted/rejected graph lifetime after zero and nonzero backward, fresh/frozen replay, fixed/trainable coupling, NN gradients, all target rapidities and the earlier exact-zero regressions. No full historical acceptance suite was run.
