# Experimental frozen-network C2 continuation

Source: `56b10e4`, `phase4_c2_priority/final.pt`, iteration 21. All 15914 neural
parameters, N0 and the complete optimizer remain unchanged. Only C2 and bounded
sigma0 profiling are used. No real BK backward or coupling gradient is run.

`scripts/phase4_c2_frozen.py` first expands and bisects a cheap locally connected
feasibility branch under the original training model, original physical scalar
ranges, original input-domain screening and loss ceiling 2.2999. The initial
spectral/physical guards are constant for a frozen N0; every actual BK candidate
still repeats their full original audit. This is a checked local branch, not a
global certificate for every possible C2 or another initial network.

The resolved fixed-network interval is approximately
C2=[0.616269100165,0.750888295892]. Both ends hit the original loss ceiling.
The upper interior candidate 0.7508880209083632 is inset by four measured
log-C2 bracket widths. This is an optimization safeguard; the ceiling is not
changed. Actual candidates +0.012, +0.024 and requested +0.048 (clipped to the
resolved feasible interior) each get one fresh MC=100000/seed=7 adaptive BK flow.
Static Filon resources are reused, and coupling/importance resources use actual
current C2. All existing five-Y and three-pair spectral protections are retained.

Only three candidate forwards were needed. The upper interior candidate passed,
leaving no resolved positive C2 range, so a second search block was skipped.
Final C2=0.7508880209083632, sigma0=80.00000000000004, original training
loss=2.2998997586822867. The remaining loss margin is 2.413177e-7. This is the
current frozen network's fitting limit, not a universal physical C2 bound or a
demonstrated minimum of the BK objective.

100k joint spectral loss fell 14.0633104489 -> 9.05746084023. Y10 negative points
fell 435 -> 375 and rises 247 -> 188. The single final 500k/seed=7 check retained the
existing protections: negative points 435 -> 373, rises 244 -> 183. Y2/4/6/8 stayed
satisfied. All active ordering losses improved, but violations remain.

At the fitting boundary one cheap virtual NN direction was checked using the
existing reduced QP. Every original Y0 curvature row was included, with six
near-active rows. The original-data descent candidate reduced training loss but
failed the existing curvature safeguard; it was not accepted. Network, N0 and
optimizer were restored exactly. No current-C2 BK gradient was computed or used
to claim spectral descent for that virtual candidate.

Final checkpoint remains iteration 21 because the network did not update. It
contains the original-format model, exact joint state, unchanged optimizer,
complete N0/r/k, scalar results, trajectories/spectra references and final audit.
Saved source gradients still refer to C2=0.7170627787883473, **not** final C2;
their mismatch is explicitly recorded. No historical failure is marked passed.

```bash
PYTHONPATH=src:.testdeps:scripts python -u scripts/phase4_c2_frozen.py
PYTHONPATH=src:.testdeps:scripts python scripts/verify_phase4_c2_frozen.py
PYTHONPATH=src:.testdeps:scripts python scripts/report_phase4_c2_frozen.py
```

Canonical full .pt artifacts remain in the formal run's sibling
`phase4_c2_frozen/`. All checks, failed cheap model evaluations, candidate
decisions, the virtual QP, cost and plots are archived in
[the actual report](results/phase4_c2_frozen/RUN_REPORT.md). Total wall time was
551.12s. Two CPU bracket-policy tests passed. The original training loss is the
original frozen DIS objective; true HERA chi2 was not recomputed. Physical
kernels, UV cut, formal margins/floors and acceptance_gate are unchanged.
