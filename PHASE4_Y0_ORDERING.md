# Background experimental Phase4: matched Filon Y0 ordering

Source: `ec8bd20` and the actual completed
`phase4_cross_rapidity/final.pt` network (iteration 6). This starts from that
network and its SGD momentum, not an earlier archive. C2=0.6793682990014769,
sigma0=80.0000004, original architecture and all 15914 amplitude parameters
are retained. Original initial hard guards and training-loss ceiling 2.2999
are unchanged. BK solver, physical kernels, UV cut, accepted-stage caching,
exact-zero skipping and historical acceptance_gate are unchanged.

## Background job and live records

The process is launched with a detached session and file-backed stdout/stderr,
so it continues after the interactive turn ends. Its canonical directory is:

```
/home/a/xie/nlobk_formal/3phase_gamma_flexible/results/gamma1_scalar01_seed_22/phase2_restart_y0_logconcave/phase4_y0_ordering/
```

Read `status.json`, `RUN_REPORT.md`, `updates.csv` and `run.log` there for the
actual current results. The requested maximum is **10 effective updates**;
goals or local search failure stop it earlier. A running job is not evidence
that ten updates or high-budget validation have finished.

Checkpoints and optimizer states are saved after each accepted proposal.
Prediction-only, initial-guard and dynamic rejections are recorded separately.
Failure exceptions write `failure.txt` and a failed status. No old experiment
directory is overwritten. If interrupted, preserve this run and its `last.pt`;
the driver deliberately refuses to overwrite an existing run.

## Actual array preflight (no additional BK evolution)

Y0 is evaluated with **the identical formal Filon plan** as evolved spectra:
same `r[:-1]`, quintic log-N interpolation, oscillatory moments, taper,
normalization and integration domain. It is computed from the live NN output
Tensor. The previous reference-subtracted initial guard remains unchanged;
the new ordering uses the matched-plan spectrum requested here.

The existing source trajectories at 100000 and 500000 points supply Y>0.
The matched-plan Y0 gradient probe is finite and nonzero (N0-gradient norm
1307.1344); this is not another BK gradient campaign.

| Ordering pair | 100k violations in [2,11] | 500k violations | Stable negative nodes |
|---|---:|---:|---:|
| 0 -> 2 | 655 | 657 | 648 |
| 2 -> 4 | 1081 | 1077 | 1068 |
| 0 -> 4 | 850 | 861 | 805 |
| 0 -> 6 | 0 | 0 | 0 |
| 0 -> 8 | 0 | 0 | 0 |
| 0 -> 10 | 0 | 0 | 0 |

The normal low-k main crossings against Y0 occur near 0.1501, 0.1908,
0.2274, 0.2623 and 0.2972 GeV, all below the 2 GeV lower edge. The Y2/Y4
normal low-k crossing is also outside the window. Within the declared window,
Y0/Y2 returns through equality near 4.252 GeV and Y0/Y4 has repeated crossings
near 2.552, 4.710, 6.511 and 9.385 GeV. These array-based intermediate inversions
are the **experimental** restoration target, not a new universal physics law.
Outside-window crossings are recorded and no asymptotic ordering is imposed.

Active restoration pairs are therefore **0->2, 2->4, 0->4**. The already
satisfied 0->6, 0->8 and 0->10 relations are audited and protected in the same
window. There is no imposed 4->6->8->10 chain or intermediate-rapidity condition.

## Loss and graph

Each active pair uses the original scale
`max(0.01/(1+(k/2)^2)^2,1e-9)` and

```
residual = (S_earlier - S_later) / scale,  2 <= k <= 11
pair_loss = max(relu(residual))^2
          + mean(top32(relu(residual))^2)
          + mean_over_full_window(relu(residual)^2)
```

Initial pair weights are 0.5085313833 (0->2), 40.5535951699 (2->4) and
4.2966012413 (0->4). New anchors initially contribute one quarter of the
primary BK loss each; the inherited Y2/Y4 coefficient is retained. The extra
full-window term reaches violations outside Top32. All ordering requirements
are experimental; formal floor and strict-decrease margin are not changed.

The existing five-target positivity/strict-decrease loss is retained. One BK
evolution still reaches Y=10 with original internal adaptive steps. Only its
five selected spectra plus the inexpensive Y0 transform enter the loss.
All terms are combined in **one actual BK backward**. The direct Y0 path and
the evolved path both propagate into the original NN parameters.

Original-data and joint-spectral gradients from that same backward are reused
for step-local coefficient adjustment. The active gradient is the exact
linear combination `g_data + weight*g_spectral`. No second BK VJP is run to
adjust this scalar coefficient. Coefficients are frozen during each candidate
comparison and not differentiated through as an optimizer control.

## Candidate checks and stopping

The original constraint projection is reused. Before a candidate BK evolution:

1. Check predicted joint and joint-spectral descent from the saved gradients.
2. Check the linearized original-loss cap.
3. Run the exact cheap original initial guards and original loss evaluation.

Only then run a fresh adaptive BK candidate. Acceptance protects the original
five-target primary penalties/counts, the active ordering maxima and full-window
mean-square violations, and already satisfied ordering. It requires actual
joint/spectral decrease and preserves the original 2.2999 cap. A rejection
restores both model and optimizer. Each gradient point permits at most three
dynamic trial forwards; searches without a valid direction stop and retain
their failures rather than force updates or relax physical thresholds.

Every accepted update records five-target negativity, floor, rising, flat and
strict counts; all pair losses, maximums, mean squares, widths in k/log k and
minimum gaps; positive-only ratios to Y0; original loss, initial guards,
predictions, actual decrease, times, full N0, spectra and full replay.

## Conditional 1% branch and final validation

First-stage normalized and relative margins are both zero. Only if all active
zero-margin orderings are restored and reliable positive spectra still contain
1% contact, a separate `relative_gap_1pct/` branch tests one update using
`S_later >= 1.01*S_earlier`. The main zero-margin checkpoint is preserved.
Its support uses positive spectra above the empirical existing-budget error
envelope; this is not a rigorous quadrature certification. The branch also
protects all restored zero-margin relations. If its conditions are unmet, no
1% experiment is executed and the reason is recorded.

Exactly one fresh **500000/seed7** evaluation is reserved for the final chosen
network after the update phase. Its presence is confirmed only by
`final_500000/objectives.json`. The background job then writes `final.pt`,
`full_spectra_before_after.png`, `Y0_Y2_Y4_zoom.png` and final structure checks.
Portable results are exported to `results/phase4_y0_ordering/` when it ends.
No HERA refit, radial/kernel analysis, additional rapidity loss or historical
gradient campaign is scheduled. Production gradient acceptance remains unpassed.

## Tests and invocation

Nine tests pass: the existing five-target/rollback and ordering checks, plus
Y0 graph connectivity, full-window gradients outside Top32, and independent
1% relative-gap semantics. The first unit-test log is retained: its initial
counter incorrectly counted a strict-zero CatBackward probe as a BK VJP;
the corrected counter distinguishes zero from nonzero cotangents.

```bash
export PATH=/home/a/xie/nlo-bk/nlo_bk_cluster_clean/.venv/bin:$PATH
export PYTHONPATH=src:.testdeps:scripts
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export TORCH_CUDA_ARCH_LIST=12.0 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -u scripts/phase4_y0_ordering.py --updates 10
```

The current instance is already running in the background. Do not launch a
second instance against the same output; an exclusive lock and overwrite
checks prevent conflicting writers.
