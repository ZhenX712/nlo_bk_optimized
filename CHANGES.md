# 修改文件清单

## Differentiable BK Spectral Refiner（experimental）

- 新增 `src/nlo_torch/spectral_refiner/` 的 Tensor/文件接口、原 residual 聚焦目标、独立收敛证据分类及已有优化器适配层。复用现有 CUDA VJP、离散伴随、Filon、QP、物理振幅 B、信赖域和向内余量，不重写这些算法。
- `scripts/run_spectral_refiner.py` 为独立入口。`refiner_archive.py`、`refiner_regression.py` 封存第41步并重新核验接口的轨迹、谱与梯度。`refiner_strict.py`、`refiner_positivity_recovery.py` 保存相互独立的真实恢复实验和实际连续接受链。
- `refiner_network_inventory.py`、`refiner_network_screen.py`、`refiner_network_precision.py`、`refiner_network_extension.py`、`refiner_run_queue.py` 核对真实网络输出来源与正式约束。`refiner_hera.py` 使用冻结生产 DIS 和原407点相关χ²，固定网络、C²与σ₀，按用户要求只允许总χ²不增加。
- `refiner_smoothness.py` 独立计算 MC/seed、积分、径向与快度离散证据。`refiner_gradient_acceptance.py`、`refiner_gradient_queue.py`、`refiner_fresh_directions.py` 在独立目录执行原严格梯度 gate 与 fresh 动态诊断。`diagnose_frozen_masks.py` 自动选择实际失败方向并改善有限差分验证的相消处理，验收容差不变。
- `multi_rapidity.py`、`physical_search.py`、`restoration_long.py` 增加实验快度与实际自由度支持，保留历史默认值。`numerical_mp.py` 在原完整多精度积分中加入正式 log-N 上截断根分段，支持真实网络的精确饱和节点，不修改物理定义。
- `refiner_long.py`、`refiner_analysis.py`、`refiner_figures.py`、`refiner_qp_diagnostics.py`、`verify_spectral_refiner.py` 保存长轨迹、成本、失败和独立核验。新增 `tests/test_spectral_refiner.py`。
- 新增四份主报告及独立 [results/spectral_refiner](results/spectral_refiner)。大型 `.pt` 依照既有规则留在本机，Git保存可移植数组、谱、配置、日志和文件哈希。原生产 CUDA、UV cut、积分定义、正式物理阈值与历史 acceptance_gate 保持原样。

- 追加数值复核支持的resume持久化、输入/配置缓存绑定与逐次失败归档。真实网络输出的共享采样径向/半步对照由 `refiner_frozen_grid_diagnostic.py`、`refiner_rhs_grid_diagnostic.py` 保存；`refiner_inventory.py` 对本地大型掩码及replay一并生成SHA256清单。

- 修复新增包装层漏传adaptive协议和Sobol首点默认dtype问题；生产solver默认值及物理内核均未修改。错误比较完整撤回封存，原六次有效adaptive更新不受影响。添加真实fresh第41步回归、采样首点核验和受控错误复现，修复后全套98项测试通过。

## 数值条件与可行余量恢复（experimental）

- `scripts/numerical_archive.py` 封存第 36 步并核验 SHA256。`numerical_inputs.py`、`numerical_run.py` 读取实验初态与实际更新后梯度，复核 399 点独立分支。
- `scripts/adjacent_spectrum.py` 增加直接相邻差及 VJP。全网格与局部精度核验由 `numerical_screen.py`、`numerical_accumulate.py/.cpp`、`numerical_mp.py`、`numerical_extra.py`、`numerical_precision_report.py`、`numerical_vjp.py` 完成。新增 `tests/test_adjacent_spectrum.py` 及 pyproject.toml 的 precision 可选依赖。
- `scripts/numerical_calibration.py`、`numerical_search.py`、`numerical_local.py`、`numerical_control.py`、`numerical_control_mp.py` 负责经验余量、多精度否决、真实续跑与匹配半径诊断。
- `scripts/numerical_long.py`、`numerical_analysis.py`、`numerical_limits.py`、`numerical_figures.py`、`numerical_inventory.py`、`verify_numerical_margin.py` 负责双 seed 长演化、结果汇总、工作集敏感性、作图与核验。原 `physical_search.py` 和 `verify_physical_amplitude.py` 仅调整实验输出目录及日志的选择，默认行为不变。
- [实验总报告](NUMERICAL_CONDITIONING.md) 链接四份专题报告和 [独立结果目录](results/numerical_margin_restoration)。生产源码、原正式阈值、历史结果目录与梯度验收 gate 均未更改。

## 物理振幅度量对照与第 23–36 步续跑（experimental）

- 入口与数据恢复由 `scripts/physical_amplitude.py`、`physical_search.py`、`physical_edges.py`、`physical_protocols.py` 完成。复用原 Jacobian、QP、信赖域、正式审计与真实 BK。
- `scripts/physical_inward.py` 和 `physical_recovery.py` 记录独立向内保护对照与第 35 步耗尽后的恢复。保持原验收边界。
- `scripts/physical_attribution.py`、`physical_diagnostics.py`、`physical_replay_analysis.py`、`physical_failures.py`、`physical_gauss_audit.py`、`physical_long.py` 负责径向与乘子、方向与种子、分支、失败 QP、高 k 相消及长快度诊断。
- `scripts/physical_comparison.py`、`physical_ledger.py`、`physical_figures.py`、`verify_physical_amplitude.py` 汇总分支成本、图和独立检查点证据。新增 `tests/test_physical_amplitude.py`。
- `scripts/multi_rapidity.py`、`multi_rapidity_search.py`、`multi_analysis.py`、`multi_directional.py`、`multi_long.py` 增加可选目录、日志、工作点和度量诊断接口。 `radial_ablation.py` 对加权坐标的诊断应用相同的梯度变换，`verify_constrained_candidates.py` 可选返回违规极值。
- 新增 [主报告](PHYSICAL_AMPLITUDE_RESTORATION.md)、[计时对照](MULTISTEP_METRIC_COMPARISON.md)、[γ′ 报告](GAMMA_METRIC_INTERACTION.md)、[径向归因](RADIAL_CONTRIBUTION_EVOLUTION.md)，在 [长快度报告](LONG_RAPIDITY_VALIDATION.md) 前追加本轮结果。README 增加导航，独立输出位于 [results/physical_amplitude_restoration](results/physical_amplitude_restoration)。
- 保留旧实验、生产核、自动微分、积分、边界与 acceptance_gate。大型 PyTorch 缓存在实验机，仓库中保留数值数组、采样记录、哈希、完整实测日志及恢复说明。

## 2026-12-12 多快度约束恢复（experimental）

- `scripts/multi_rapidity.py`、`multi_rapidity_search.py`、`multi_early.py`、`multi_guards.py` 从第 13 步恢复，计算分快度目标、稀疏演化 VJP、低快度保护和四配置验收。
- `scripts/multi_metric.py`、`multi_long.py`、`multi_mechanism.py` 分别执行独立度量对照、长快度验证和代表性响应分解。
- `scripts/multi_directional.py` 仅做事后方向导数复核。`verify_multi_rapidity.py` 核实磁盘数据、采样、梯度、违规位置和接受链。
- `scripts/multi_analysis.py`、`multi_conflicts.py`、`multi_tables.py`、`multi_controls.py`、`multi_postprocess.py` 汇总工作集诊断、径向贡献、冲突、图表和时间。
- 复用脚本 `adaptive_restoration.py`、`constrained_initial_state_optimization.py`、`restoration_attribution.py`、`restoration_response.py`、`restoration_long.py`、`verify_adaptive_restoration.py` 增加可选参数，保留历史默认设置。
- `tests/test_multi_rapidity.py` 覆盖聚焦目标、切片梯度、度量、保护条件及违规位置迁移。
- `results/multi_rapidity_restoration/`、`MULTI_RAPIDITY_RESTORATION.md`、`RAPIDITY_GRADIENT_CONFLICTS.md`、`METRIC_SENSITIVITY.md`、`GAMMA_ACTIVE_CONSTRAINTS.md`、`LONG_RAPIDITY_VALIDATION.md`、`README.md`、`CHANGES.md` 收录实验和复现说明。历史长快度报告原文保留。
- 未修改 `src/`、生产物理核、正式谱策略、历史结果或 acceptance_gate。

## 2026-12-12 自适应信赖域与径向响应（experimental）

- `scripts/adaptive_restoration.py` 从历史更新后梯度续跑，保留扫描、KKT、拒绝及四组独立复核。
- `scripts/constrained_initial_state_optimization.py` 增加可选乘子记录、额外审计点和并行正式积分入口，并修正冲突记录的 NumPy 整数序列化。默认投影目标和正式阈值保持原值。
- `scripts/radial_ablation.py`、`scripts/restoration_attribution.py` 处理限制组重解与逐步径向分析。
- `scripts/restoration_factors.py`、`scripts/restoration_response.py`、`scripts/restoration_long.py` 分析真实源项、谱响应、稀疏 VJP 及前向长快度延伸。
- `scripts/verify_adaptive_restoration.py` 独立核对采样点、梯度与接受链并导出逐 epoch 的 importance grid。
- `scripts/report_adaptive_restoration.py`、`tests/test_adaptive_restoration.py` 和四份独立报告，记录在 `results/adaptive_trust_region_restoration/`。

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
