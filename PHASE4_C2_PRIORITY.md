# Experimental C2-priority Phase4 continuation

Source: `3410c56`, `phase4_alternating_scalars/final.pt`, iteration19.
`scripts/phase4_c2_priority.py` restores exact physical-log scalar state,
all 15914 network parameters, the complete network SGD optimizer, weight control
and the accepted step limit. It reuses the source's matching 100k trajectory and
500k validation baseline; no source checkpoint is screened or overwritten.

Each C2 block freezes network values and N0 and tests relative log increments
+0.006, +0.012. If both pass all existing guards and the larger increment lowers
the actual joint spectral loss further, the third candidate is +0.024. Otherwise
it bisects the accepted/failed interval, or the feasible-parent/first-failure
interval when both fail. Each block makes at most three candidate BK forwards.
Original parameter ranges, initial constraints, original loss ceiling 2.2999 and
the scalar lower bound 80 are unchanged. Every candidate first profiles sigma0
on the original bounded DIS objective and passes the cheap original checks.

The best passing C2 candidate supplies its already computed stage-cache graph to
the network block. C2 and sigma0 are fixed during its combined backward. Each
network gradient point uses one real BK backward; accepted candidate graphs are
reused. The existing reduced QP, checkpoint snapshots, full rejection rollback,
and exact-zero adjoint skipping are retained.

The run initially attempts three effective network updates. It records C2 loss
decrease divided by all C2-block wall time and network loss decrease divided by
all network-block wall time, including rejected attempts. A second bounded C2
block is allowed when its measured rate exceeds the network rate by 1.5x; the
remaining network budget brings the total to at most five effective updates.
This 1.5 ratio is a scheduling control, not a physical threshold. If C2 has no
advantage, the remaining budget goes to network updates with C2 fixed. Local
network failure is recorded rather than bypassing an initial constraint.

Positivity and strict decrease remain limited to Y=2,4,6,8,10. Existing ordering
0->2,2->4,0->4 uses k=[2,11], margin0, max+Top32 and the full-window squared term;
fulfilled ordering0->6,8,10 is protected. No other intermediate rapidity or
evolved gamma constraint is introduced. The formal Filon plan is reused and
each fresh adaptive BK call binds its geometry to the actual current C2.

Only the final effective candidate receives one MC500000/seed7 forward. No C2
gradient, finite-difference check, frozen-mask diagnostic, HERA refit, historical
gradient rerun, kernel decomposition or other physical analysis runs here.
Earlier failures and the historical acceptance_gate remain unchanged.

```bash
PYTHONPATH=src:.testdeps:scripts python -u scripts/phase4_c2_priority.py
PYTHONPATH=src:.testdeps:scripts python scripts/verify_phase4_c2_priority.py
PYTHONPATH=src:.testdeps:scripts python scripts/report_phase4_c2_priority.py
```

Canonical artifacts are in the formal source run's sibling
`phase4_c2_priority/`. `block_*/` retains candidate decisions, gradients, all
accepted/rejected attempts, exact inputs, optimizer snapshots and C2/replay
bindings. `blocks.json` separates scalar and network changes and costs.
The actual completed results are recorded in
`results/phase4_c2_priority/RUN_REPORT.md`, with complete .pt data remaining local.
The original training objective uses the existing frozen DIS path; it is not a
new true HERA chi2 measurement.

## Actual outcome

Two blocks used six actual C2 candidate forwards. All six passed the existing
protections. The selected C2 is 0.7170627787883473; sigma0 remains at the original
80 lower bound to machine precision. The 100k joint spectral loss fell
21.7666966635 -> 14.0633104489. C2 contributed 98.17% of the actual decrease;
its measured decrease per second was about 60 times the network block's rate.

Only two network updates passed (iteration21); the requested three-to-five
network updates were **not completed**. Thirty-two cheap rejections hit the
existing initial Y0 curvature guard. These local searches do not prove global
physical infeasibility. The two-block computation budget ended without evidence
of a C2 local optimum; every tested C2 increase still improved the actual loss.

The unique final 500k/seed7 check kept all previously passed protections and
improved Y10 negative points 497 -> 435, rising intervals 306 -> 244. Initial
guards passed and the original training loss was 2.27739339185 < 2.2999. Y10
and active ordering violations remain; this is partial restoration. Total wall
time was 1553.27s. No new coupling gradient check ran, and no failed historical
check changed status.

Final checkpoint: the formal run's `phase4_c2_priority/final.pt`, iteration21.
It retains the legacy model, exact joint state, full optimizer, full N0 and grids,
and the matching already computed final-point NN gradient (no extra backward).
See [the actual report](results/phase4_c2_priority/RUN_REPORT.md).
