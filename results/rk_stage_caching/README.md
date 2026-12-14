# RK stage cache experiment

See [implementation, tests, benchmark and limits](../../RK_STAGE_CACHING.md).

- `checkpoint_forward.json`, `stage_cache_forward.json`: fresh full adaptive runs, identical physical trajectory and sampling/step metadata.
- `comparison.json`, `benchmark.csv`, `benchmark.json`: three-mode actual sparse/dense timings, full gradient errors and native-call counters.
- `*_gradient.npz`: complete 571-node gradients and four NN parameter-gradient tensors.
- `fixed_replay.json`: explicit full-grid cached replay parity and VJP check.
- `update.json`, `update.npz`: the only actual accepted experimental update and fresh dynamic trajectory.
- `tests.log`: 32 passed. Lifetime/initial comparison failures and recovery logs are preserved.
- `nf4_roundoff_diagnostic.json`, `full_grid_atomic_roundoff.json`: numerical discrepancy controls; pointwise failures are not hidden.

Normwise gradient agreement is recorded; the fixed componentwise Y2 diagnostic is not fully passed. Historical acceptance_gate is unchanged and unpassed. Default remains checkpoint; cache is opt-in. No HERA, long-rapidity/multi-seed repeat audit, radial analysis or initial-state screening was run. Large replay/QP `.pt` files remain local under the existing repository policy.
