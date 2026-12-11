# 真实 NLO BK 初态梯度优化验收（experimental）

已完成 3 次实际下降更新；低预算初始 Loss=0.000720919523404，末次接受 Loss=0.000717082711295。高预算结果与物理约束分别验收，不据低预算下降宣称成功。

**结论：真实 BK 梯度驱动的聚合 Loss 下降已验证，谱物理验收失败；原 acceptance_gate 不变。**

Source: `/home/a/xie/nlobk_formal/3phase_gamma_flexible/results/archive/smooth_y0_old_emulator_seed_22`. Fixed C² = 0.77971565338098747.
Native radial nodes: 571; formal momentum nodes: 8002. Exact initial zero/one counts: 0/4.
Independent FP64 logits cover the native grid; exact 0/1 nodes and the original fixed lower-r boundary remain fixed. The anchored sigmoid reproduces the input bit-for-bit.
Real CUDA BK, adaptive RK2, 2048 Sobol points, fixed C², and differentiable Filon are used. No neural network, emulator, HERA loss or C² optimization is used.

The source has documented negative real-BK spectra. Positivity uses the original floor and momentum normalization. The experimental loss averages positivity and strict-decrease residuals equally over five momentum bands and all output rapidities. Original formal checker results are reported separately.

Effective updates: **3**; optimization status: `complete`.

| Update | Before dynamic loss | After dynamic loss | N0 gradient norm | Accepted alpha |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.000720919523 | rejected | 20.0812628 | none |
| 1 | 0.000720919523 | 0.000718105951 | 20.0812628 | 3e-05 |
| 2 | 0.000718105951 | 0.000717214987 | 54.9489755 | 3e-06 |
| 3 | 0.000717214987 | 0.000717082711 | 23.5198798 | 3e-06 |

Line searches use the L2-normalized negative gradient in the independent logits; full dLoss/dN0 and the separate -dLoss/dN0·Delta N0 prediction are retained. Every trial retains predicted and actual decreases, replay and fresh adaptive loss, perturbation norms, boundary checks, time and memory. A zero initial loss is never classified as descent success.

| MC points | Seed | Initial formal loss | Optimized formal loss | Both losses improve / metric regressions / physical pass |
| --- | --- | ---: | ---: | --- |
| 100000 | 7 | 0.0116659453 | 0.0116422245 | True / 4 / False |
| 100000 | 59 | 0.0121709441 | 0.0121457277 | True / 4 / False |
| 500000 | 7 | 0.0115823944 | 0.0115585194 | True / 4 / False |
| 500000 | 59 | 0.0115496368 | 0.0115256396 | True / 4 / False |

High-budget improvement on every checked seed: **False**.
A decrease at low budget is not physical acceptance. Any equal or worse high-budget outcome is retained as a failure. Full per-rapidity positivity, rebound, flat/strict-slope counts, initial gamma, saturation radius and monotonicity are in each cross-validation record. The independent formal Gauss24/40 routine is called on the same grid, normalization and taper.

**低预算限制：2048 点初始轨迹在保存的动量/快度网格上无负谱，负谱项为零；非零总 Loss 来自回升/严格递减约束。因此低预算下降只验证该谱形 Loss 的下降方向，不能宣称修复了正式高预算的负谱。**

## Physical comparisons

| MC | Seed | State | Formal floor violations (all Y,k) | Rising intervals | Strict/flat violations | gamma min/max | R(N=0.5) | Initial monotonicity violations |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| 100000 | 7 | initial | 301 | 1678 | 1678 | 0 / 0.866501 | 11.4893687 | 0 |
| 100000 | 7 | optimized | 301 | 1692 | 1692 | 0 / 0.866502 | 11.4893653 | 0 |
| 100000 | 59 | initial | 319 | 1735 | 1736 | 0 / 0.866501 | 11.4893687 | 0 |
| 100000 | 59 | optimized | 319 | 1749 | 1749 | 0 / 0.866502 | 11.4893653 | 0 |
| 500000 | 7 | initial | 301 | 1684 | 1684 | 0 / 0.866501 | 11.4893687 | 0 |
| 500000 | 7 | optimized | 301 | 1697 | 1697 | 0 / 0.866502 | 11.4893653 | 0 |
| 500000 | 59 | initial | 301 | 1689 | 1689 | 0 / 0.866501 | 11.4893687 | 0 |
| 500000 | 59 | optimized | 301 | 1702 | 1702 | 0 / 0.866502 | 11.4893653 | 0 |

Full physical acceptance on every high-budget case: **False**.

Actual after-state gradients, with exact replay/next-before reuse checks and a final-state backward, are in `after_gradients.json`; step-source gradients have separate labels.

**物理失败定位：优化后初态 Y=0 在 k=2.20546–2.24388 GeV 新增 15 个回升区间，Gauss24/40 独立确认 15 个。最大相邻回升 3.13259e-08，对应积分不确定度上界 7.39656e-14。该变化发生在初态，因此会出现在所有 MC 预算与 seed。聚合 Loss 允许不同快度/动量约束之间的权衡，降低总 Loss 尚未保证逐项物理约束。**

Fresh MC=500000/seed=7 original-initial trajectory vs archived formal production trajectory: identical initial=True, same nominal sampling/seed/C²=True, max |Delta N| through Y=2=8.97726e-13.

## Gradient replay and memory

- Update 1: trajectory bitwise equal=True; full gradient max difference=9.76996e-15; FW+BW peak=2948.539 MiB; passed=True.
- Update 2: trajectory bitwise equal=True; full gradient max difference=1.39888e-14; FW+BW peak=2949.125 MiB; passed=True.
- Update 3: trajectory bitwise equal=True; full gradient max difference=2.08722e-14; FW+BW peak=2949.125 MiB; passed=True.
Early optimization peak_bytes records measured forward memory; these independent replay checks include the complete backward.

Initial low-budget trajectory: Filon vs independent formal Gauss40 max absolute discrepancy 1.21645e-11; Gauss24 vs40 7.50333e-12.

## Frozen-mask trajectory diagnostic

Status: `complete`. Analytic directional derivative: -2.0554331073924947.
Historical diagnostic uses the original failing 0.8-MV test only; the optimization uses the separate real inverse initial condition. Recorded stages: 195; accepted steps: 39. All five stages of each accepted adaptive trial are recorded; the full-step error-only midpoint has zero adjoint weight. Rejected trials are not part of the accepted discrete map.
The original UV masks come from CUDA cut_diagnostics. Diagnostic CUDA clones retain the original integral nodes, weights, reduction and physical expressions. Production forwards are unchanged.

| Epsilon | Dynamic FD | Fixed UV FD | Fixed UV + other amplitude branches FD | UV effect | Other branch effect | Remaining FD − VJP | Frozen strict check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0.0001 | -2.061799989 | -2.055432589 | -2.055432589 | -0.0063674 | 0 | 5.1882e-07 | True |
| 5e-05 | -2.054817044 | -2.055432505 | -2.055432505 | 0.00061546 | 0 | 6.028e-07 | True |

The split is an ordered counterfactual: freeze UV first, then other amplitude branches; interactions are assigned in that order. The remaining frozen-branch FD residual contains FP64 cancellation and finite-epsilon truncation as well as any analytic error; it is not automatically attributed to the backward. Original tolerances remain 2e-6 + 5e-4*|analytic|.

## Tests

40 passed in 328.16s (0:05:28)

Additional real-input bundle round-trip and tamper detection: 3 passed in 0.89s

## Execution interruption

{"operation": "high-budget cross validation", "exit_code": 143, "signal": "SIGTERM", "reason": "Not provided by execution environment; no Python numerical exception was reported", "completed_records": ["cross_mc100000_seed7_initial", "cross_mc100000_seed59_initial", "cross_mc100000_seed7_optimized"], "recovery": "Resume completed immutable records and rerun unfinished case; preserve original log"}
The interrupted case was restarted from saved complete records; the original log is retained.

## Failures and limits

- "No candidate decreased both replay and dynamic losses"
- "Previous larger-step line search failed; continuing smaller scales without removing any trial"
- {"high_budget_worsened_or_equal": {"samples": 100000, "seed": 7, "initial_loss": 0.011665945339215974, "optimized_loss": 0.011642224497916355, "initial_formal_loss": 0.011665945339171112, "optimized_formal_loss": 0.011642224497832854, "passed": false, "physical_metrics_regressions": [{"y": 0.0, "metric": "rising_intervals", "before": 0, "after": 15}, {"y": 0.0, "metric": "strict_decrease_violations", "before": 0, "after": 15}, {"y": 0.8, "metric": "rising_intervals", "before": 34, "after": 35}, {"y": 0.8, "metric": "strict_decrease_violations", "before": 34, "after": 35}], "physical_accepted": false, "losses_improved": true}}
- {"high_budget_worsened_or_equal": {"samples": 100000, "seed": 59, "initial_loss": 0.012170944085102282, "optimized_loss": 0.012145727737808865, "initial_formal_loss": 0.012170944085001096, "optimized_formal_loss": 0.012145727737732002, "passed": false, "physical_metrics_regressions": [{"y": 0.0, "metric": "rising_intervals", "before": 0, "after": 15}, {"y": 0.0, "metric": "strict_decrease_violations", "before": 0, "after": 15}, {"y": 1.2, "metric": "rising_intervals", "before": 213, "after": 214}, {"y": 1.2, "metric": "strict_decrease_violations", "before": 213, "after": 214}], "physical_accepted": false, "losses_improved": true}}
- {"high_budget_worsened_or_equal": {"samples": 500000, "seed": 7, "initial_loss": 0.011582394351456278, "optimized_loss": 0.011558519371119645, "initial_formal_loss": 0.011582394351386941, "optimized_formal_loss": 0.011558519371005755, "passed": false, "physical_metrics_regressions": [{"y": 0.0, "metric": "rising_intervals", "before": 0, "after": 15}, {"y": 0.0, "metric": "strict_decrease_violations", "before": 0, "after": 15}, {"y": 0.8, "metric": "rising_intervals", "before": 36, "after": 37}, {"y": 0.8, "metric": "strict_decrease_violations", "before": 36, "after": 37}], "physical_accepted": false, "losses_improved": true}}
- {"high_budget_worsened_or_equal": {"samples": 500000, "seed": 59, "initial_loss": 0.011549636795871057, "optimized_loss": 0.011525639639727414, "initial_formal_loss": 0.011549636795771893, "optimized_formal_loss": 0.011525639639617287, "passed": false, "physical_metrics_regressions": [{"y": 0.0, "metric": "rising_intervals", "before": 0, "after": 15}, {"y": 0.0, "metric": "strict_decrease_violations", "before": 0, "after": 15}, {"y": 0.8, "metric": "rising_intervals", "before": 39, "after": 40}, {"y": 0.8, "metric": "strict_decrease_violations", "before": 39, "after": 40}], "physical_accepted": false, "losses_improved": true}}

Full-grid positivity means the saved rapidities and archived momentum nodes, with no continuum guarantee. Frozen sampling, importance adaptation and accepted steps are differentiated only through the accepted RK states. Frozen-mask forwards are diagnostics only. Timing of concurrent low-budget optimization and mask diagnosis includes GPU contention. Binary plans, masks, gradients and trajectories remain local under results/experimental_gradient_optimization/.

## Figures

- [initial state](results/experimental_gradient_optimization/figures/initial_state.png)
- [initial gradient](results/experimental_gradient_optimization/figures/initial_gradient.png)
- [delta initial](results/experimental_gradient_optimization/figures/delta_initial.png)
- [spectra all rapidities](results/experimental_gradient_optimization/figures/spectra_all_rapidities.png)
- [loss history](results/experimental_gradient_optimization/figures/loss_history.png)
- [budget seed validation](results/experimental_gradient_optimization/figures/budget_seed_validation.png)
- [initial gamma](results/experimental_gradient_optimization/figures/initial_gamma.png)
- [high budget spectra](results/experimental_gradient_optimization/figures/high_budget_spectra.png)
- [initial spectrum rebound](results/experimental_gradient_optimization/figures/initial_spectrum_rebound.png)

Per-rapidity/per-momentum-band negative contributions: `results/experimental_gradient_optimization/band_loss_contributions.csv`.
