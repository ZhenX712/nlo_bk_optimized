# Experimental joint Phase4 continuation

Source: `b14a280`, `phase4_y0_ordering/final.pt`, iteration 16. The immutable
source has C2 = 0.6793682990014769 and sigma0 = 80.0000004. This continuation
preserves all 15914 network parameters, original initial constraints, physical
scalar ranges, and the original training objective ceiling 2.2999.

## Public trainable-coupling interface

```python
layer = DifferentiableBKSpectralLoss(
    r, k, config, plan=formal_plan, seed=7, backward_mode="stage_cache"
)
result = layer(network(r), log_c2=log_C2)
loss = original_loss + weight * result.total_loss
loss.backward()
```

The live FP64 scalar reaches the existing analytic CUDA coupling VJP. The fixed
`layer(N0)` and `layer(N0, C2=fixed_value)` interfaces remain valid. Supplying
both fixed C2 and log_c2 is rejected. `SpectralRefiner.evaluate` also accepts
log_c2. Each fresh adaptive solver call builds its own state at the actual C2;
only the static Filon geometry is shared. Replay metadata records adaptation C2,
and the result records evaluated C2. Frozen replay intentionally keeps baseline
samples/steps at a perturbed evaluated C2. These fields are bookkeeping only;
the solver's host-scalar/analytic-VJP design is unchanged.

## Joint parameter coordinates

`scripts/phase4_joint_scalars.py` shares the original amplitude network and uses
physical logs for both scalars. At the source, dlog(sigma0)/draw_sigma0 is about
5e-9; dlog(C2)/draw_C2 is about 0.5532. Using physical logs avoids the inherited
sigma sigmoid saturation without changing its physical range [80,120] or C2's
original range. Machine-representable interior endpoints allow finite legacy
raw-scalar export. Checkpoints contain both the exact joint state and a legacy
model_state; the joint state is authoritative for exact joint continuation.

The existing reduced QP searches coordinates delta_parameters = D delta_z.
Default block scales are 0.000125 for the network L2 norm, 0.01 for log(C2), and
0.002 for log(sigma0). The joint trust radius bounds their normalized L2 norm.
The inherited SGD momentum is transported to gradient coordinates D*g; new
scalar buffers start empty. Rejections restore the full model and optimizer.

All original initial guards and the 2.2999 ceiling are checked before a fresh
BK forward. Sigma profiling uses the unchanged correlated original objective
and one cached DIS prediction at the candidate network/C2, within the remaining
trust radius. Sigma never enters BK. The original loss uses the original frozen
DIS model; an improvement is **not** a measurement of true HERA chi2.

## Objectives and acceptance

One evolution to Y=10 and one combined backward cover positivity and strict
decrease at Y=2,4,6,8,10, plus experimental ordering 0->2, 2->4, 0->4 on
k=[2,11]. Ordering retains zero margin, max+Top32 and full-window squared
violation. Already satisfied ordering 0->6,8,10 and all target positivity/shape
conditions are protected. No 1% gap or intermediate rapidity objective is added.

Same-gradient reweighting precedes the reduced QP. Wrong predicted directions
are rejected cheaply. A dynamic candidate must lower the spectral objective,
keep the component protections, satisfy all initial guards and the original
loss ceiling, and lower the weighted joint score. An accepted graph supplies
the next gradient without another forward. Only the final candidate receives
one 500000-point seed-7 forward.

## Execution

Use the repository FP64 CUDA environment and `PYTHONPATH=src:.testdeps:scripts`:

```bash
python -u scripts/phase4_joint_scalars.py --updates 5
```

Default artifacts are in the original formal run's sibling
`phase4_joint_scalars/`. Existing experiment directories cannot be overwritten.
The log, original source hash, scalar conditioning, sigma profile, actual/replay
C2 bindings, full checkpoints, optimizer states, gradients, spectra, trajectories,
candidate decisions and timings are retained. `validation/gradient_validation.json`
records the representative coupling finite difference and cache/checkpoint
comparison. `history.json`, `trials.json`, and `status.json` distinguish actual
accepted updates, failures, and rejected trials.

The historical production acceptance_gate remains unchanged and unpassed.
This minimal coupling diagnostic is independent of that gate. No production
kernel, UV cut, quadrature definition or physical threshold is changed.

The actual joint-gradient attempt stopped before any optimizer update: the
100k/Y10 representative coupling check failed at all three tested epsilons.
UV-frozen replay also failed; freezing every existing interpolation branch
crossed a positive-log domain. All records remain in
[the blocked-run report](results/phase4_joint_scalars/RUN_REPORT.md).
The subsequent [alternating continuation](PHASE4_ALTERNATING_SCALARS.md) uses
forward-only C2 selection and fixed-scalar network gradients instead; these
failures and the strict production gate are unchanged.
