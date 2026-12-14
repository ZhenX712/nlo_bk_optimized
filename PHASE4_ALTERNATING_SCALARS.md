# Experimental alternating scalar / network Phase4

This continuation starts from `b14a280`, the unchanged iteration16
`phase4_y0_ordering/final.pt`. It retains the trainable log_c2 public API, but
**does not use its gradient to update C2**. The previous failed coupling checks
remain in `results/phase4_joint_scalars/`; none is relabelled as passed.

`scripts/phase4_alternating_scalars.py` reuses the original network, original
DIS-based training objective, initial guards, reduced QP, SGD state, stage cache,
and exact-zero skipping. No production integration or kernel is changed.

The C2 block freezes all network values and the complete N0. It first evaluates
delta log(C2)=+0.001 and +0.003 relative to iteration16. At most one additional
candidate is allowed: +0.006 if both pass, a nearby increment if one passes, or
+0.0003 if neither passes. Every candidate first passes the original initial
guards and the training objective ceiling 2.2999, with bounded sigma0 profiling
on the original range. Only then does one fresh MC100000/seed7 trajectory run to
Y=10. No derivative, finite difference, mask scan or gradient prediction is used
to select C2.

Acceptance requires actual improvement of the primary positivity/decrease loss
and all three ordering losses, component protections from the existing Phase4
loop, and the original initial conditions. A fixed per-flow scalar snapshot
keeps accepted candidate graphs valid while later C2 trials change the model
scalar. Network weights remain unchanged throughout this block. Static Filon
resources are reused; adaptive coupling/importance resources are fresh.

The best passing candidate supplies the first network gradient graph. If none
passes, the source C2 is retained. Both scalars require no gradient during the
network block; all 15914 network parameters retain their gradients. The existing
combined original+BK backward and reduced QP perform up to three accepted network
updates by default. Rejected proposals restore the complete model and optimizer.
Sigma profiling happens before cheap audits, and sigma0 is fixed during each
gradient calculation. It never enters BK. An accepted candidate graph supplies
the next gradient without another evolution.

Losses constrain only Y=2,4,6,8,10, plus the existing differentiable Y0 anchor for
ordering 0->2, 2->4, 0->4 on k=[2,11]. The formal floor, strict margin, max+Top32,
full-window square term, zero ordering margin, and protection of ordering
0->6,8,10 are unchanged. No 1% spacing or intermediate rapidity constraint is
added. Original model constraints and scalar physical bounds are unchanged.

Only the final effective spectral candidate receives one MC500000/seed7 forward.
The exact source high-budget baseline is reused. A failed final validation is
reported as failed, even when the low-budget updates were accepted.

```bash
PYTHONPATH=src:.testdeps:scripts python -u scripts/phase4_alternating_scalars.py --updates 3
```

Canonical artifacts are in the original formal run's sibling
`phase4_alternating_scalars/`: candidate decisions, profiles, native replay
bindings, original network gradients, accepted/rejected updates, complete
checkpoints, spectra, trajectories and timings. Existing runs cannot be
overwritten. Final portable checkpoints preserve a legacy `model_state`, exact
physical-log `joint_state` and the network optimizer state.

This remains experimental. The original training loss uses the existing frozen
DIS path; it is not a new true HERA chi2. Historical production gradient
acceptance remains unpassed. No additional coupling-gradient validation, HERA
refit, radial analysis, kernel decomposition, seed scan or intermediate rapidity
optimization is performed.

## Completed run

The three actual C2 trials passed; +0.006 was selected, giving
C2=0.6834567619188565 and sigma0=80.00000000000004. Three network updates were
accepted (iteration19). All 15914 network elements changed. The original model
restores the portable checkpoint, with maximum CPU/CUDA N0 discrepancy 1.11e-16.

At MC100000 the joint spectral loss fell 23.4255263 -> 21.7666967; Y10 negative
points fell 505 -> 495 and rises 316 -> 306. The single MC500000 validation passed
the existing improvement/protection criteria: negative points 508 -> 497, rises
316 -> 306. Initial guards and Y2/4/6/8 stayed satisfied. The original training
loss rose 2.26147029 -> 2.26594867, remaining below 2.2999.

This is partial restoration: Y10 and the three active ordering pairs still
violate their targets. The run took 1193.10s. Three dynamic network candidates
were accepted; four additional candidates failed the cheap Y0 curvature guard.
No new C2 gradient checks were performed.

See [the actual report](results/phase4_alternating_scalars/RUN_REPORT.md) for
all budgets, component metrics, decisions, timings and artifact hashes. Complete
checkpoints/replays remain in the canonical formal run's
`phase4_alternating_scalars/`; use `final.pt` (iteration19) for continuation.
