# 修改文件清单

`torch_nlo_clean/` 是受保护的生产版本，未修改。`src/nlo_torch/` 是独立副本；
下列是相对于生产副本的新增和实际修改，其余复制文件内容一致。

## 实际修改

- `src/nlo_torch/__init__.py`
- `src/nlo_torch/bk/__init__.py`
- `src/nlo_torch/bk/evolution.py`
- `src/nlo_torch/numerics/integration.py`
- `src/nlo_torch/numerics/interpolation.py`

## 新增实现

- `src/nlo_torch/bk/autograd_kernels.py`
- `src/nlo_torch/bk/differentiable.py`
- `src/nlo_torch/bk/gradient_reference.py`
- `src/nlo_torch/custom_kernels/bk/dual64.cuh`
- `src/nlo_torch/custom_kernels/bk/k1/autograd64.cu`
- `src/nlo_torch/custom_kernels/bk/k1/dual_physics.cuh`
- `src/nlo_torch/custom_kernels/bk/k1/vjp.cuh`
- `src/nlo_torch/custom_kernels/bk/k2_kf/autograd64.cu`
- `src/nlo_torch/custom_kernels/bk/k2_kf/dual_physics.cuh`
- `src/nlo_torch/custom_kernels/bk/k2_kf/vjp.cuh`
- `src/nlo_torch/custom_kernels/bk/vjp_reduce64.cuh`
- `src/nlo_torch/dis/differentiable.py`
- `src/nlo_torch/numerics/momentum_differentiable.py`
- `src/nlo_torch/numerics/quadrature_replay.py`

## 工程、测试及结果

- `scripts/benchmark_forward_kernels.py`
- `scripts/benchmark_gradients.py`
- `scripts/diagnose_cut_masks.py`
- `scripts/diagnose_initial_rhs.py`
- `scripts/generate_cuda_sources.py`
- `scripts/neural_initial_state_demo.py`
- `scripts/plot_gradient_diagnostics.py`
- `scripts/recheck_final_backend.py`
- `scripts/refine_directional_check.py`
- `scripts/run_large_acceptance.py`
- `scripts/summarize_results.py`
- `scripts/write_final_report.py`
- `tests/test_bk_gradients.py`
- `tests/test_dis_gradients.py`
- `tests/test_momentum_gradients.py`
- `tests/test_tensor_pipeline.py`
- `pyproject.toml`、`.gitignore`、`README.md`、`VALIDATION.md`、`NUMERICAL_FINDINGS.md`、`REPORT.md`
- `results/`：原生产版本 SHA256、构建和测试日志、benchmark JSON/CSV、采样重放及轨迹、诊断图、安装 wheel。
