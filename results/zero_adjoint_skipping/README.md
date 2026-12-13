# Exact-zero checkpoint adjoint skipping

See [implementation, tests, measured speedup and limits](../../ZERO_ADJOINT_SKIPPING.md).

- `baseline.json` / `baseline.npz`: one real step13 adaptive Y=10 forward, all five spectra.
- `comparison.json` / `benchmark.csv` / `gradients.npz`: same-graph full versus skipped reverse, full gradient vectors and native-call counters.
- `native_roundoff_context.json`: comparison with the existing original-gradient archive.
- `update.json` / `update.npz`: one protected metric B update and fresh dynamic Loss decrease.
- `stage_memory.json`: one-checkpoint graph-retention timing and memory estimate, not a new adjoint.
- `tests.log`: final unit/regression suite. Original exact-equality failures and the budget-binding startup failure are retained separately.

Historical acceptance_gate is unchanged and not passed. No HERA, Gauss, multi-seed, historical-gate or radial screening run was performed.
