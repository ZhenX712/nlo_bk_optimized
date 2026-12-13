# Experimental five-rapidity differentiable BK Loss

See [interface, measured results and limitations](../../LIGHTWEIGHT_BK_SPECTRAL_LOSS.md).

- `input.json`, `input.npz`: single real step13 source, exact input, C2, r/k and free-node mask.
- `summary.json`: three experimental accepted updates, complete failed/rejected records.
- `baseline/`, `update_*/try_*/`: trajectories, five target spectra, gradients, replay and decisions.
- `refined_initial_state.npz`: full final initial state with its parameterization anchor.
- `direction_check.json`: representative replay center-difference check, not historical gate.
- `benchmark.csv`, `benchmark.json`: four measured forward/combined-backward states.
- `final_mc500000_seed7/review.json`: final-only dynamic budget increase and initial Gauss24/40 guard.
- `tests.log`: 14 passed. Full sampling `.pt` files are kept locally under the existing repository policy.

Accepted states: `update_01/try_03`, `update_02/try_01`, `update_03/try_00`.
The three earlier initial-gamma rejects and `update_02/try_00/interrupted.json` remain saved.
This is partial restoration, with 134 Y=2 negative points remaining. Production acceptance_gate is unchanged and not passed.
