# Lightweight Differentiable BK Spectral Loss

Experimental interface based on b887677. Production kernels, UV cuts, quadrature,
boundaries, formal thresholds and historical acceptance_gate are unchanged.

## Calling from an FP64 network

```python
from nlo_torch.spectral_refiner import DifferentiableBKSpectralLoss

# Initialize ONCE on fixed CUDA FP64 grids. Reuse the original formal Filon plan.
constraint = DifferentiableBKSpectralLoss(
    r, k, bk_config, C2=0.77971565338098747,
    plan=formal_filon_plan, target_rapidities=(2, 4, 6, 8, 10), seed=7,
)
optimizer.zero_grad(set_to_none=True)
N0 = network(features).reshape_as(r)  # FP64 Tensor in [0,1], no detach/NumPy
result = constraint(N0)
loss = result.total_loss + existing_initial_physics_loss(N0)
loss.backward()                     # ONE combined backward, all five spectra
optimizer.step()
```

See `examples/bk_spectral_loss.py`. The layer returns `positivity_loss`,
`monotonicity_loss`, `total_loss`, live `spectra[5,Nk]`, `rapidities`, exact
trajectory `indices`, independently focused losses per rapidity, and per-rapidity
negative/floor/strict/rising/exact-flat counts and maximum normalized violations.
`flow` contains the original full r/y/N trajectory and replay. Metric tensors
are detached diagnostics; the losses and spectra retain their computation graph.

Each call performs ONE real adaptive RK2 evolution to Y=10. The original 0.2
output schedule and internal adaptive stages are retained. Exact target indices
are [10,20,30,40,50], verified against actual output coordinates (FP64 rounding
allowed; absent targets raise an error). Only these FIVE states are sent to
Filon. There is no initial-state or intermediate-rapidity spectral Loss here.
No evolved gamma or high-order smoothness constraint is introduced.

For each target and each component the original focused penalty is
`max(relu(residual))**2 + mean(top32(relu(residual))**2)`.
Each component combines the five independent penalties as `sum + max`, then
`total = positivity + monotonicity`. Positivity floor is 1e-12, strict decrease
margin 1e-4; normalization is the original momentum-dependent definition, with
all adjacent intervals including band junctions. Flat means exact FP64 equality,
as in the formal report. No logarithm of the spectrum is taken.

The static Filon geometry is initialized once. Providing a plan avoids setup I/O;
omitting it uses the existing source-checkout formal plan factory/cache, including
its [600,850] taper, rmax=850, 8192 panels, 24 moments, quintic log-N interpolation,
2*pi normalization and exclusion of the last BK boundary node. A raw untapered
`make_filon_plan` is not a substitute for the formal plan. Sampling geometry is
recomputed/adapted for each fresh input, then recorded for its adjoint; it is not
reused unchanged between different inputs. `profile=True` synchronizes CUDA and
reports BK forward, five-slice Filon and Loss wall times. Default profiling is off.

## Actual experiment and benchmark

Results and commands are saved in `results/lightweight_bk_spectral_loss/`.
One existing accepted step13 physical input was selected because it has real
Y=2 violations; no checkpoint screening or test MV substitute was used.
Configuration: 571 radial / 8002 formal momentum nodes, 566 free FP64 logits,
fixed C2, MC=100000, seed7, adaptive RK2, Ymax=10.

The initial full forward/backward completed. The input gradient norm was
94899.2663 and all values were finite. A representative projected physical-
amplitude direction gave analytic derivative -0.07487547056 and fixed-replay
central difference -0.07487543527 (relative error 4.714e-7, epsilon=0.1 along the
saved actual Delta N direction). The forward retains dynamic UV and Loss branches;
this local result does not replace the historical production gradient gate.

The separate small CUDA smoke test uses a 31-node FP64 neural-network output,
MC=32 and actual BK/Filon (31 k nodes, reduced test Filon plan). It verifies nonzero finite gradients for every network parameter,
one BK call, one selected-state Filon call and exactly one reverse visit to each
accepted RK checkpoint. Target-index and legacy public-interface regressions are
also included in `tests/test_bk_spectral_loss.py` and `tests/test_spectral_refiner.py`.

| State | Total | Positivity | Strict decrease | Y=2 negative | Y=2 rising / strict |
|---|---:|---:|---:|---:|---:|
| 0 | 7.395447507 | 0.014450393 | 7.380997115 | 139 | 362 / 362 |
| 1 | 7.319861513 | 0.013742098 | 7.306119415 | 138 | 361 / 361 |
| 2 | 7.247247144 | 0.013062816 | 7.234184328 | 136 | 360 / 360 |
| 3 | 7.176379296 | 0.012400596 | 7.163978700 | 134 | 360 / 360 |

Total Loss decreased 2.962%; positivity Loss decreased 14.185%.
Y=4,6,8,10 each retained zero negative, floor, strict, rising and exact-flat violations at every accepted state. Y=2 exact-flat count remained zero. All three updates passed the initial Filon/physical guard and unchanged continuous gamma' audit. This is partial restoration, not full feasibility.

| Update | Actual Delta N L2 | Predicted decrease | Actual decrease | rho | QP seconds |
|---|---:|---:|---:|---:|---:|
| 1 | 1.428953e-05 | 0.07487547 | 0.07558599 | 1.009489 | 17.200 |
| 2 | 1.413735e-05 | 0.07283907 | 0.07261437 | 0.996915 | 15.676 |
| 3 | 1.401701e-05 | 0.07109263 | 0.07086785 | 0.996838 | 11.052 |

All trust radii were 2e-5. All 566 initial degrees remained available. Three earlier cheap candidates were rejected for continuous gamma' violations; their snapshots and decisions are retained. One subsequent attempt was interrupted after its QP/candidate snapshot; no completed trajectory or decision was saved. The precise stop stage is unknown and partial BK work cannot be excluded. No rejected or incomplete direction is counted as accepted.

RTX 5080, FP64. Timing excludes plan setup, QP, file I/O, initial guards and direction checks. Synchronization is enabled for measurement. Complete below means Loss forward plus its single combined backward, including Filon/Loss backward; each full trajectory had 57 accepted RK checkpoints.

| State | BK forward s | Filon s | Loss s | BK backward s | Complete s | Peak allocated GB |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 115.264 | 0.06069 | 0.00120 | 209.540 | 324.930 | 3.297 |
| update_01/try_03 | 113.862 | 0.00861 | 0.00112 | 208.925 | 322.847 | 3.402 |
| update_02/try_01 | 114.038 | 0.00923 | 0.00113 | 209.361 | 323.460 | 3.402 |
| update_03/try_00 | 114.050 | 0.00865 | 0.00114 | 209.272 | 323.363 | 3.402 |

Normal optimization reuses the accepted candidate graph. The complete non-resumed third update (backward of its parent, projection/initial checks, candidate forward and saving) took 334.625 s. The second update reused a saved parent gradient after interruption, so its recorded wall time must not be presented as a normal full iteration. The first update also includes two replay forward evaluations for the one direction check. The final state was differentiated once to save its own gradient and benchmark; this extra terminal measurement is not a fourth optimization update.

Detailed timing: `benchmark.csv` / `benchmark.json`; per-state `performance.json`. There are four completed fresh differentiable trajectories (initial plus three candidates), two additional no-grad replay trajectories for verification, and four combined backward measurements. There are no five-fold BK evolutions or component-by-component backward calls. All-stage checkpoint recomputation inside one adjoint is retained unchanged.

Tests: **14 passed** (`tests.log`). Runtime logs: `run.log`, `resume.log`, `resume_after_interrupt.log`; full local replay, state, gradient and decision files accompany each accepted state.

## Reproduction

```bash
export PATH=/home/a/xie/nlo-bk/nlo_bk_cluster_clean/.venv/bin:$PATH
export PYTHONPATH=src:.testdeps:scripts
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TORCH_CUDA_ARCH_LIST=12.0
python -u scripts/run_lightweight_bk_spectral_loss.py --updates 3
# If interrupted after a saved state and its own backward, resume without recomputation:
python -u scripts/run_lightweight_bk_spectral_loss.py --resume-baseline --max-trials 5
# Outside the training loop only:
python -u scripts/run_lightweight_bk_spectral_loss.py --final-check
python -m pytest tests/test_bk_spectral_loss.py tests/test_spectral_refiner.py -q
```

The initial three continuous-gamma failures and the interrupted second-update
attempt are retained. Resume verifies the exact input binding, original parameter
anchor, saved logits/amplitudes and that state's own gradient. It never reuses an
older state's gradient for a newer input. Existing dense extremum separation and
physical-amplitude metric B (regularizer 0.001) are reused. Every candidate first
passes initial Filon/physical constraints and the original continuous gamma'
audit; rejected initial candidates do not incur BK. Accepted candidate graphs are
retained for the next iteration rather than rebuilding the trajectory. Candidates
must lower actual dynamic focused Loss, preserve already feasible target slices,
and not increase an existing target's maximum positivity violation.

The training loop does not perform four-configuration validation, independent
Gauss, multiprecision, HERA, historical gate checks or mechanism analysis. A final
single MC500000/seed7 dynamic check and an initial-only independent Gauss24/40
check are separate. Large immutable replay .pt files remain local, as before.

## Limits

This is an experimental first-derivative training interface. Sampling adaptation,
RK accept/reject choices, UV branch changes and active Loss-set changes are not
smooth trainable operations. Fixed C2 and fixed r/k geometry only; no double
backward. CUDA and FP64 are required. The original checkpoint adjoint recomputes
stages; all accepted rapidity steps remain connected. Concurrent calls should
not share the mutable API or default-dtype sampling scope.

The layer exposes penalties, not a guarantee of feasible network optimization.
The caller must retain existing initial gamma, gamma nonincrease, small-r,
monotonicity, spectrum and boundary controls. This experiment audits only the five
requested evolved rapidities; no claim is made about intervening slices, HERA
fit retention, complete spectrum restoration or production gradient acceptance.


## Final check outside the training loop

MC500000, seed7, fresh dynamic adaptive BK to Y=10; same C2, grids and formal
Filon plan. The before trajectory is the archived identical step13 input and
configuration (full BK metadata, grids and bit-exact N0 checked), with its five
selected states transformed by the same plan.

| Metric | Before | After |
|---|---:|---:|
| Total | 7.290231426 | 7.072341105 |
| Positivity Loss | 0.014094904 | 0.012078256 |
| Strict-decrease Loss | 7.276136522 | 7.060262849 |
| Y=2 negative / floor points | 138 | 134 |
| Y=2 rising / strict intervals | 363 | 360 |
| Y=2 minimum spectrum | -1.1553584184e-04 | -1.0692131828e-04 |
| Y=2 maximum normalized positivity violation | 0.059903204 | 0.055489709 |
| Y=2 maximum normalized strict violation | 1.350870038 | 1.330705361 |

Y=4,6,8,10 remained free of negative, floor, rising, exact-flat and strict
violations. The final initial-only independent Gauss24/40 guard passed, with no
newly broken initial inequality. Continuous gamma' passed at every accepted
state; final independent pointwise gamma' residual maximum is
-8.909681e-13, with the original 1e-12 threshold unchanged.

The high-budget forward took 262.574 s; five-slice
Filon 0.00862 s; Loss 0.00109 s;
peak allocated memory 3.599 GB. Independent final
initial Gauss/gamma audit took 118.118 s and is
excluded from training iteration time. No high-budget backward was requested or
run. Only this final candidate received this extra budget/audit; there was no
four-configuration validation inside the loop.

This confirms partial improvement for this seed at both budgets. It does not
certify other seeds, intermediate rapidities, complete restoration or the
historical dynamic gradient acceptance_gate. The remaining 134 negative points
and 360 strict-decrease violations at Y=2 are explicitly failures of feasibility.

Full before/after metrics: `results/lightweight_bk_spectral_loss/final_mc500000_seed7/review.json`.
Exact input and final bundles: `input.npz` and `refined_initial_state.npz` in the
result directory; final logits are relative to the saved `logits_anchor`.
