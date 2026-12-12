# 修改文件清单

## 2026-12-12：径向贡献诊断

- 新增 `scripts/analyze_radial_restoration.py`：原始至最终、各步的五联图，共享 log r
  坐标；按原始 N0 与固定 r 分区统计离散 GδN，并核对保存的预测下降。
- 新增 `tests/test_radial_attribution.py`、`RADIAL_ATTRIBUTION.md` 及
  `results/constrained_gradient_optimization/radial_attribution/` 内的 CSV/NPZ/PNG/PDF。
- 原有报告增加径向诊断入口，生成器保留该节；原始轨迹、梯度与物理验收状态不变。

## 2026-12-12：experimental constrained restoration

- 新增 `scripts/constrained_initial_state_optimization.py`：原始归档输入、高 MC 预算
  分项梯度、全 566 维 QP、逐点初态约束保护与 γ 非增恢复、真实动态候选验收和交叉验证。
- 新增 `scripts/validate_constrained_directions.py`：真实物理初态的完整 RK stage
  固定分支与动态 UV 分支方向导数诊断。
- 新增 `scripts/report_constrained_optimization.py`、`tests/test_constrained_restoration.py`、
  `CONSTRAINED_OPTIMIZATION.md` 及独立 `results/constrained_gradient_optimization/`。
- 新增 `scripts/verify_constrained_candidates.py`：投影方向 FD、候选 replay 下降、
  fresh repeat 时间/显存与完整轨迹一致性、五次样条 γ′ 全部分段极值检查。
- `pyproject.toml` 增加可选 `restoration` QP 依赖；README 补充实验入口。
- 本次未修改 `src/nlo_torch/`、`torch_nlo_clean/`、旧实验或 `acceptance_gate`。

## 2026-12-12：experimental 真实初态梯度优化

- 新增 `scripts/direct_initial_state_optimization.py`：读取指定正式反演初态、全网格
  FP64 logits、实际 replay/动态 BK 双重下降检验，以及高 MC 预算和独立 seed 验证。
- 新增 `src/nlo_torch/bk/frozen_mask_diagnostics.py`、
  `scripts/generate_frozen_mask_diagnostics.py`、两个 `frozen_mask64.cu` 和
  `scripts/diagnose_frozen_masks.py`：记录接受轨迹的全部 RK trial stage，诊断固定
  UV mask 及其他振幅分支；原生产 CUDA forward 不变。
- 新增 `scripts/verify_optimization_replays.py` 和
  `scripts/report_initial_state_optimization.py`：梯度/轨迹重放、显存测量、图表及报告。
  `scripts/complete_optimization_gradient_records.py` 补齐每次更新后的实际初态梯度，
  与产生该步的更新前梯度分别保存。
- 新增 `tests/test_frozen_mask_diagnostics.py`、
  `tests/test_direct_initial_state_optimization.py`；实验记录位于
  `results/experimental_gradient_optimization/`，结论见 `OPTIMIZATION_VALIDATION.md`。
- 已有 VJP、离散 RK2 adjoint、Filon/DIS backward 和 `acceptance_gate` 均未修改。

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
