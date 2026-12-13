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
