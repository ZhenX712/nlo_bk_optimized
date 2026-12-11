# 验收实测记录

此表由 `scripts/summarize_results.py` 从原始 JSON 生成。`timed_only` 和
`running` 不代表梯度验收通过。每个 JSON 保留方向、epsilon、解析导数、中心差分、
绝对/相对误差、接受步长及 importance grid 指纹；同名 `.pt` 保存完整采样重放和轨迹。
GPU 为 RTX 5080，部分早期测量与其他验证进程并发，时间是实际观察值，不是独占性能承诺。
早期记录可能使用逐操作样条反传；最终样条 VJP 的确认以测试及重放复检记录为准。
完整演化方向检验使用 `abs_error <= 2e-6 + 5e-4*abs(analytic)`；因此接近零的
方向导数可能有更大的相对误差，必须同时查看 JSON/CSV 中的绝对误差。
逐核 PyTorch 参考的容差更严，见测试代码。所有早期失败均保留。

| 原始记录 | 节点 | Y | MC 点数 | 方法 | 初态比例 | 状态 | forward s | backward s | peak MiB | 轨迹最大差 | 最大 FD 相对误差 | 方向数 | 最终后端复检 |
|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| [adaptive_571_y2_mc2048_interior.json](results/adaptive_571_y2_mc2048_interior.json) | 571 | 2 | 2048 | adaptive | 0.8 | interrupted_for_vjp_optimization | 59.21 | 85.08 | 11.33 | 0 | 0.0005833 | 2 | 未完成 |
| [adaptive_571_y2_mc2048_mv.json](results/adaptive_571_y2_mc2048_mv.json) | 571 | 2 | 2048 | adaptive | 1 | failed | 45.68 | 51.63 | 11.24 | 0 | 0.00267 | 1 | 未完成 |
| [benchmark_101_y1_mc100000.json](results/benchmark_101_y1_mc100000.json) | 101 | 1 | 100000 | fixed | 0.8 | passed | 1.817 | 3.577 | 16.26 | 0 | 0.0001357 | 6 | 通过 |
| [benchmark_101_y1_mc2048.json](results/benchmark_101_y1_mc2048.json) | 101 | 1 | 2048 | fixed | 0.8 | passed | 1.053 | 0.8057 | 4.868 | 0 | 7.871e-06 | 6 | 通过 |
| [benchmark_101_y1_mc500000.json](results/benchmark_101_y1_mc500000.json) | 101 | 1 | 500000 | fixed | 0.8 | passed | 4.887 | 12.83 | 78.3 | 0 | 0.0001126 | 6 | 通过 |
| [benchmark_31_y0.2_mc100000.json](results/benchmark_31_y0.2_mc100000.json) | 31 | 0.2 | 100000 | fixed | 0.8 | passed | 0.8179 | 0.1464 | 15.69 | 0 | 0.0004539 | 6 | 通过 |
| [benchmark_31_y0.2_mc500000.json](results/benchmark_31_y0.2_mc500000.json) | 31 | 0.2 | 500000 | fixed | 0.8 | passed | 0.2438 | 0.7342 | 71.72 | 0 | 3.931e-05 | 6 | 通过 |
| [benchmark_31_y02_mc512.json](results/benchmark_31_y02_mc512.json) | 31 | 0.2 | 512 | fixed | 0.8 | passed | 0.5339 | 0.05285 | 0.2842 | 0 | 2.807e-06 | 6 | 通过 |
| [benchmark_571_y2_mc2048.json](results/benchmark_571_y2_mc2048.json) | 571 | 2 | 2048 | fixed | 0.8 | failed | 8.886 | 21.02 | 11.22 | 0 | 1.722 | 6 | 未完成 |
| [fixed_571_y2_mc2048_mv.json](results/fixed_571_y2_mc2048_mv.json) | 571 | 2 | 2048 | fixed | 1 | failed | 22.46 | 50.17 | 11.22 | 0 | 0.002568 | 6 | 未完成 |
| [large_571_y10_mc100000.json](results/large_571_y10_mc100000.json) | 571 | 10 | 100000 | adaptive | 0.8 | failed | 115 | 427.4 | 107.9 | 0 | 0.002796 | 6 | 未完成 |
| [large_571_y10_mc2048.json](results/large_571_y10_mc2048.json) | 571 | 10 | 2048 | adaptive | 0.8 | passed | 72.38 | 136 | 13.19 | 0 | 0.001681 | 6 | 通过 |
| [large_571_y10_mc500000.json](results/large_571_y10_mc500000.json) | 571 | 10 | 500000 | adaptive | 0.8 | timed_only | 275 | 612.6 | 535.3 | 0 | — | 0 | 未完成 |
| [large_571_y2_mc100000.json](results/large_571_y2_mc100000.json) | 571 | 2 | 100000 | adaptive | 0.8 | failed | 57.75 | 121.5 | 33.96 | 0 | 0.001418 | 6 | 未完成 |
| [large_571_y2_mc2048.json](results/large_571_y2_mc2048.json) | 571 | 2 | 2048 | adaptive | 0.8 | passed | 68.41 | 137.8 | 11.33 | 0 | 0.0003313 | 6 | 通过 |
| [large_571_y2_mc500000.json](results/large_571_y2_mc500000.json) | 571 | 2 | 500000 | adaptive | 0.8 | timed_only | 276.3 | 501.1 | 166.6 | 0 | — | 0 | 未完成 |
| [large_571_y4_mc100000.json](results/large_571_y4_mc100000.json) | 571 | 4 | 100000 | adaptive | 0.8 | failed | 71.89 | 151.6 | 52.45 | 0 | 0.0006899 | 6 | 未完成 |
| [large_571_y4_mc2048.json](results/large_571_y4_mc2048.json) | 571 | 4 | 2048 | adaptive | 0.8 | passed | 45.2 | 83.26 | 11.8 | 0 | 0.0001384 | 6 | 通过 |
| [large_571_y4_mc500000.json](results/large_571_y4_mc500000.json) | 571 | 4 | 500000 | adaptive | 0.8 | timed_only | 172.8 | 394.4 | 258.8 | 0 | — | 0 | 未完成 |

失败记录会保留在表中。初态比例为 1 的 MV 尾部存在精确 N=1，因此 r≈100 的
中心扰动 N(1-N) 为零，不能用来验收该处独立自由度；这些试验不代替比例 0.8 的
完整网格验收。固定 h=0.1、571 节点、比例 0.8 的试验出现后期扰动放大和 UV cut
分支切换，详见 `results/benchmark_571_y2_mc2048.cut_diagnostics.json`。
