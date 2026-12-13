# 运行与恢复

基线提交为 22bc6a41892490a3865418da07086e13a481599c。需要原工作区的生产 CUDA 扩展、正式物理来源、Filon plan、历史 replay 和网络 checkpoint。可安装项目的 dev、plots、restoration、precision 可选依赖。精确累加的回归测试另需 g++。

本机环境如下。

```bash
cd /home/a/xie/nlo_bk_optimized_autograd
export PATH=/home/a/xie/nlo-bk/nlo_bk_cluster_clean/.venv/bin:$PATH
export PYTHONPATH=src:.testdeps:scripts:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TORCH_CUDA_ARCH_LIST=12.0
python scripts/refiner_archive.py
python scripts/refiner_regression.py
python scripts/run_spectral_refiner.py --resume41 --updates 3
python scripts/refiner_strict.py
python scripts/refiner_network_inventory.py
python scripts/refiner_network_screen.py
python scripts/refiner_run_queue.py
```

网络筛查脚本读取真实导出的初态，核对原 checkpoint 和导出哈希。网络权重冻结，实际优化只更新完整径向网格。DirectHERA 使用真实 BK 长轨迹和既有 DIS 实现计算 407 个拟合点的相关 χ²，固定各网络原 C² 与 σ₀，不做拟合。用户允许的总 χ² 增量为 0。未完成真实计算的候选不具备 HERA 保护通过状态。

独立历史检查在新的结果目录中运行，保留原 gate 数值。原始 results/large_571_* 不改写。

```bash
python -u scripts/refiner_gradient_acceptance.py 500000
python -u scripts/refiner_gradient_acceptance.py 100000
python scripts/diagnose_frozen_masks.py --stem results/spectral_refiner/gradient_acceptance/100000/results/large_571_y2_mc100000 --output results/spectral_refiner/gradient_acceptance/frozen/y2 --eps 0.00002 0.00001
python scripts/diagnose_frozen_masks.py --stem results/spectral_refiner/gradient_acceptance/100000/results/large_571_y4_mc100000 --output results/spectral_refiner/gradient_acceptance/frozen/y4 --eps 0.00002 0.00001
python scripts/diagnose_frozen_masks.py --stem results/spectral_refiner/gradient_acceptance/100000/results/large_571_y10_mc100000 --output results/spectral_refiner/gradient_acceptance/frozen/y10 --eps 0.00002 0.00001
python scripts/refiner_fresh_directions.py
python scripts/refiner_smoothness.py
python scripts/refiner_qp_diagnostics.py
python scripts/refiner_analysis.py
python -m pytest -q
```

每个最终接受分支从自身接受态续算长快度。若没有接受态，脚本记录 NO_ACCEPTED_CANDIDATE。

```bash
python scripts/refiner_long.py results/spectral_refiner/positivity
python scripts/refiner_long.py results/spectral_refiner/strict
python scripts/refiner_long.py results/spectral_refiner/network/network_1/refinement
python scripts/refiner_long.py results/spectral_refiner/network/network_2/refinement
python scripts/refiner_long.py results/spectral_refiner/network/network_3/refinement
```

API 的 evaluate 保留 N0 的计算图。refine 为冻结生产网络的离散优化，不提供对 QP、候选选择或采样适应的端到端导数。CSV 与 NPZ 输入可使用 run_spectral_refiner.py，额外指定 C²、正式物理 JSON 和动量网格。Torch 输入应为可信本地文件且包含完整初态。

大型 .pt 按仓库原约定留在本机。Git 提供数组、谱、指标、失败原因、配置及文件哈希。若更换输入、物理配置或目标，应使用新的 output 目录。

数值复核追加命令如下。500000点Y4冻结重放同时读取逐位相同的Y2前缀，避免重复整次演化。NN5追加高预算径向和快度离散检查，未确认收敛的区间保持待复核。

```bash
python scripts/refiner_network_y4.py --precision-only
python scripts/refiner_grid_escalation.py
python scripts/refiner_500k_frozen_prefix.py
python scripts/refiner_runtime.py
python scripts/verify_spectral_refiner.py
```

CLI可通过`--smooth-certificate`和`--strict-certificate`读取NPZ证据，支持数组必须为bool，平滑误差必须为FP64。`--provenance`读取来源JSON。已完成HERA拟合但没有接入实际χ²计算器的候选保持provisional。新的CSV必须显式提供`--c2`。`--physics`可读取正式配置本身或包含`formal_config`的来源文件。

实验优化当前认证原571/8002网格、0.2输出间隔及原正式阈值。数值诊断的1141网格和0.1间隔不用于正式接受。Tensor evaluate可使用与其他网格匹配的Filon plan。精确零输入无法定义当前正式log-N gamma审计，refine明确失败，不增加epsilon。改变目标、C²或演化范围需要重新计算梯度，应以N0启动新输出目录。

补充诊断与归档命令：

```bash
python scripts/refiner_smoothness.py --network 1 2 3
python scripts/refiner_frozen_grid_diagnostic.py
python scripts/refiner_rhs_grid_diagnostic.py
python scripts/refiner_500k_frozen_prefix.py
python scripts/refiner_fresh_directions.py
python scripts/refiner_figures.py
python scripts/refiner_runtime.py
python scripts/refiner_analysis.py
python scripts/refiner_reports.py
python scripts/verify_spectral_refiner.py
```

新的输入/配置绑定防止跨实验复用缓存。已审核支持单独写入classification.npz，resume保留数值排除；旧检查点若缺少经复核支持而要求继续数值审核，会明确拒绝。严格递减与正性分支各自从41步出发，分支接受数不能相加为一条新演化链。500000点冻结诊断的245个stage掩码保存在本机stage_masks目录，Git记录逐stage计数和诊断数值。fresh方向检查逐次保存±扰动及真实动态轨迹终点，可从已完成的sign检查点恢复。

RK协议修复：所有新增的直接solver调用必须显式传method或replay，生产默认值保持不变。错误的fixed调用保存在protocol_invalid_fixed_default_1933。修复后的完整恢复命令如下；它们各自复用已经通过的adaptive基准。

```bash
python scripts/refiner_gradient_queue.py
python scripts/refiner_hera_prefetch.py
python scripts/refiner_protocol_recovery.py
python scripts/refiner_fresh_directions.py  # 自动追加同方向matched_dynamic对照
python scripts/refiner_regression_fresh.py
python scripts/refiner_inventory.py
python scripts/refiner_inventory.py --verify
```

fresh诊断的未扰动轨迹须与历史adaptive基准相差小于1e-12，才继续方向比较。API默认显式使用adaptive，传入replay时遵循其记录的方法。

进一步的FP64采样修复记录：SobolEngine在默认float32时会把首点缓存在float32，即使draw指定float64。首点实测相差2.421438694e-8；受控复现中adaptive轨迹最大差1.085442847e-11，固定步长错误的轨迹最大差接近1。公开接口现在临时进入FP64采样作用域并恢复调用者dtype，实验脚本显式设置FP64。原六次接受更新和历史benchmark本来就运行在全局FP64，未受影响。

```bash
python scripts/refiner_protocol_error_reproduction.py
python -m pytest -q  # 修复后实跑98项全部通过
```

HERA预计算没有产生任何被接受的修正后网络初态；已暂缓独立基线预取，缓存可用 `python scripts/refiner_hera_prefetch.py` 恢复。当前不能宣称HERA质量保持已得到修正实验验证。
