# FP64 differentiable NLO BK

[从phase2启动六快度约束](PHASE4_FROM_PHASE2.md)：实际恢复phase2/last.pt，
约束Y=0/2/4/6/8/10，排序沿用0→2、2→4、0→4及[2,11]窗口。
按用户指示移除phase3额外曲率条件。3次真实网络更新及最终500k复核均改善，
但仍有负谱、回升和排序违规；平滑证书尚未完成。
见[实际报告](results/phase4_from_phase2/RUN_REPORT.md)。

[自动拟合余量/C2循环](PHASE4_MARGIN_CYCLES.md) 从 iteration22 接续，
复用廉价非线性审计和QP，新增原训练模型的C2上界方向，保持五个快度及零margin排序。
实际完成5轮至iteration27；C2=0.8132827956，主预算谱Loss 7.59428→5.78001。
唯一500k复核通过现有保护：Y10负谱353→329、回升163→138，仍有违规。
实际运行记录、逐轮Loss/C2曲线和最终复核见
[循环报告](results/phase4_margin_cycles/RUN_REPORT.md)。历史严格梯度gate保持未通过。

[廉价网络拟合余量恢复](PHASE4_FIT_MARGIN.md) 从冻结网络续跑结果接续。
13次廉价候选检查将固定C2下原Loss降至2.28209451，打开C2=0.77018246的新空间。
仅1次主预算组合forward与1次500k复核通过；500k下Y10负谱373→353、回升183→163。
见[实际结果与全部拒绝记录](results/phase4_fit_margin/RUN_REPORT.md)。仍有谱违规，历史gate未通过。

[冻结网络的 C2 续跑](PHASE4_C2_FROZEN.md) 从 iteration21 接续，保持全部网络、
optimizer、N0 不变。廉价拟合可行范围先行筛选，仅3次候选 BK forward 即选出
C2=0.7508880209083632，原训练 Loss=2.2998997587，已接近2.2999上限。
唯一500k复核中 Y10 负谱435→373、回升244→183；仍有违规。
见[完整结果与局部方向检查](results/phase4_c2_frozen/RUN_REPORT.md)。

[C2 优先续跑](PHASE4_C2_PRIORITY.md) 从 iteration19 接续至 iteration21：
两块共6次无梯度 C2 候选，联合谱 Loss 21.7667→14.0633，C2 贡献98.17%。
网络仅2次更新通过，3–5次目标未完成；32个廉价候选触及原 Y0 曲率保护。
唯一500k复核保持改善，但仍有 Y10 和排序违规，原严格验收状态未改变。
见[完整结果与分块效率](results/phase4_c2_priority/RUN_REPORT.md)。

[Phase4 分块交替精调](PHASE4_ALTERNATING_SCALARS.md) 从 iteration16 接续：
最多3次无梯度 C2 候选、原范围内 sigma0 profiling，再固定标量完成3次网络更新至
iteration19。最终 C2=0.6834567619188565，原训练 Loss=2.26594867<2.2999；
100k 下 Y10 负谱 505→495、回升316→306，唯一500k复核保持改善。
全部初态条件和 Y2/4/6/8 保护保持，剩余违规未消除。
见[实际结果与耗时](results/phase4_alternating_scalars/RUN_REPORT.md)。
上层保留可训练 `log_c2`，但[此前方向验证失败](results/phase4_joint_scalars/RUN_REPORT.md)
没有标记为通过，本轮不使用 C2 梯度更新；原 acceptance_gate 不变。

[通用谱形修正器（experimental）](SPECTRAL_REFINER.md) 将真实 BK、原 Filon、
物理振幅 B、约束 QP 与信赖域封装为完整 FP64 初态接口。第41步独立封存，
正性、严格递减和平滑性实验分别记录；没有可靠恢复目标时不计有效更新。
另见[平滑性证据](SMOOTHNESS_OBJECTIVE_VALIDATION.md)、
[真实网络迁移及 HERA 零增量保护](NETWORK_INITIAL_STATE_TRANSFER.md)、
[独立严格梯度验收](GRADIENT_ACCEPTANCE_STATUS.md)和
[运行与恢复命令](results/spectral_refiner/REPRODUCE.md)。

[高动量精度与可行余量恢复](NUMERICAL_CONDITIONING.md) 从第 36 步继续至第 41 步。
五步均通过四组动态复核，主预算联合目标下降 27.46%，负谱点 409 → 352。
完整多精度只用于局部诊断，原正式积分、γ′ 限制和历史梯度 gate 保持不变。
详见[多精度参考](HIGH_K_PRECISION_VALIDATION.md)、[安全余量](FEASIBILITY_MARGIN_RESTORATION.md)、
[中快度结果](CONTINUED_POSITIVITY_RESTORATION.md)、[长快度复核](LONG_RAPIDITY_VALIDATION.md)及
[复现与续算](results/numerical_margin_restoration/REPRODUCE.md)。

[物理振幅度量实验](PHYSICAL_AMPLITUDE_RESTORATION.md) 从第 23 步实际状态比较了三组 A/B 控制。
选取自适应 B 继续至第 36 步，主预算联合目标下降 79.17%，负谱点 778 → 409。
Y=2 恢复正性，Y=2.2–2.8 仍有负谱，原生产动态梯度验收状态不变。
详见[计时对照](MULTISTEP_METRIC_COMPARISON.md)、[γ′ 与高 k 限制](GAMMA_METRIC_INTERACTION.md)、
[径向贡献](RADIAL_CONTRIBUTION_EVOLUTION.md)、[长快度复核](LONG_RAPIDITY_VALIDATION.md)、
[复核及恢复命令](results/physical_amplitude_restoration/REPRODUCE.md)。

[多快度约束恢复实验](MULTI_RAPIDITY_RESTORATION.md) 从第 13 步检查点继续到 Ymax=3。
附 [切片梯度与冲突](RAPIDITY_GRADIENT_CONFLICTS.md)、
[γ′ 活跃约束](GAMMA_ACTIVE_CONSTRAINTS.md)、
[度量对照](METRIC_SENSITIVITY.md) 和
[双种子 Y=10 审计](LONG_RAPIDITY_VALIDATION.md)。
[完整实验记录](results/multi_rapidity_restoration) 使用生产 FP64 BK、Filon 和独立积分，
保留所有拒绝记录。实验改善不能替代正式验收。

自适应信赖域续跑从第 3 次已接受更新的 **更新后梯度** 开始。实验记录见
[自适应恢复](ADAPTIVE_RESTORATION.md)、[径向限制对照](RADIAL_ABLATION.md)、
[BK 响应](BK_RESPONSE_MECHANISM.md) 和 [长快度审计](LONG_RAPIDITY_VALIDATION.md)。
正式链保持 566 个自由度，每步需要四组预算与种子全部通过。对照组始终独立。
运行命令、大文件依赖及未通过项目见自适应恢复报告。

五个径向量的统一对数坐标诊断见 [RADIAL_ATTRIBUTION.md](RADIAL_ATTRIBUTION.md)。
`PYTHONPATH=src python scripts/analyze_radial_restoration.py` 仅使用已保存的 FP64
梯度与受约束更新，在 CPU 上绘制初态、负梯度、实际变化、Δγ 和逐节点 GδN；
同时保留分区贡献与局部预测/实际下降的差异，不重跑 BK 或修改验收标准。

高预算约束恢复实验见 [CONSTRAINED_OPTIMIZATION.md](CONSTRAINED_OPTIMIZATION.md)。
`scripts/constrained_initial_state_optimization.py` 从同一原始正式初态起步，以 100000 点
真实负谱梯度构造 566 维 active-set QP，保护初态谱约束并恢复原阈值下的 γ 非增。
候选先经过初态验收，再运行真实 adaptive BK 与 500000 点、独立 seed 交叉验证。
安装 `.[restoration,plots]`；运行记录独立保存于 `results/constrained_gradient_optimization/`。
方向导数诊断和图表入口分别为 `scripts/validate_constrained_directions.py`、
`scripts/report_constrained_optimization.py`。该路径为 experimental，不改变历史验收门槛。

独立的完整初态优化实验见 [OPTIMIZATION_VALIDATION.md](OPTIMIZATION_VALIDATION.md)。
`scripts/direct_initial_state_optimization.py` 使用正式反演的 571 节点真实初态、
固定 C2、真实自适应 BK 和可微 Filon；先验证实际下降，再做高积分预算和独立 seed
复核。`scripts/diagnose_frozen_masks.py` 提供全 RK stage 的固定 UV/振幅分支诊断。
这些路径均标记 experimental，不改变原 `acceptance_gate`，不启动正式训练。

复现实验（需 FP64 CUDA 环境；完整交叉验证会运行多次真实 BK）：

```bash
PYTHONPATH=src python scripts/direct_initial_state_optimization.py \
  --input results/experimental_gradient_optimization \
  --output results/experimental_gradient_optimization/reproduction \
  --updates 3 --seed 7 --seeds 7 59
PYTHONPATH=src python scripts/verify_optimization_replays.py \
  --output results/experimental_gradient_optimization/reproduction
PYTHONPATH=src python scripts/complete_optimization_gradient_records.py \
  --output results/experimental_gradient_optimization/reproduction
PYTHONPATH=src python scripts/report_initial_state_optimization.py \
  --output results/experimental_gradient_optimization/reproduction
```

已归档真实初态的 FP64 CSV、原动量网格、来源配置与 SHA256；重载会校验 CSV，
不依赖原反演网络或 Emulator。精确饱和节点和生产固定下边界保持原值。
大型 `.pt` 中间产物仅保留本地；JSON、CSV、正式 Gauss24/40 对照与图表随代码保存。

独立实现位于 `src/nlo_torch/`。原生产目录 `torch_nlo_clean/` 保持不变，
原始文件 SHA256 位于 `results/production_sha256.json`，测试会检查内容和文件清单。
实际结果见 [VALIDATION.md](VALIDATION.md)，文件清单见 [CHANGES.md](CHANGES.md)。
验收中的失败与未完成项会如实保留，不能将 `loss.backward()` 能运行视为全部验收通过。
生产 UV cut 导致的实测失败及误差分解见 [NUMERICAL_FINDINGS.md](NUMERICAL_FINDINGS.md)。

## 安装与接口

需要支持 FP64 的 NVIDIA GPU、与 PyTorch 匹配的 CUDA toolkit 和 C++ 编译器。
在独立虚拟环境安装本目录，避免与生产版同名的 `nlo_torch` 导入冲突：

```bash
python -m pip install -e '.[dev]'
```

本机实际测试使用 `/home/a/xie/nlo-bk/nlo_bk_cluster_clean/.venv/bin/python`，
`PYTHONPATH=src:.testdeps`，PyTorch 2.14.1+cu130、CUDA 13.0、RTX 5080。
没有更改生产环境的 Python 包；pytest 安装在本目录 `.testdeps/`。

```python
import torch
from nlo_torch import BKConfig, solve_bk_differentiable

# r 和 N0 是调用方已有的 FP64 CUDA Tensor；N0 可以是网络输出。
# 不经过文件、NumPy、detach 或 torch.tensor(N0) 重建初态。
result = solve_bk_differentiable(
    r, N0, BKConfig(), maxy=0.2, seed=22,
    method="adaptive", checkpoint_steps=True,
)
r, y, N = result                       # N.shape == (len(y), len(r))
loss = user_loss(N)
loss.backward()

# 可选：同时对 log(C2) 求导，所有输入和梯度仍为 FP64。
log_c2 = r.new_tensor(0.0, requires_grad=True)
result = solve_bk_differentiable(r, N0, BKConfig(), 0.2, 22,
                               method="adaptive", log_c2=log_c2)
```

默认 `method="fixed"` 是显式中点 RK2，`step_size` 指定内部步长；输出间隔仍为
`config.DE_SOLVER_STEP`。生产路径使用 `method="adaptive"`，复用原来的 RK2
step-doubling 误差、接受和调步公式。每次 trial 保持原来的五次 RHS 计算；
仅误差估计使用的完整步不贡献接受轨迹梯度，接受的两个半步包含全部四个 RK stage。
不应把未做稳定性检查的固定步长用于任意初态和长快度。

## 离散公式和 backward

- K1 的原 `native64.cu`、`kernel.cu` 未改动。新增绑定复用同一 forward 源码前缀、
  同一 `(log r 面板, GL 径向节点, 平方角度映射 GL 节点)` 求积和同一 reduction。
  默认阶数为生产的 8×24；小参考实现可用相同的低阶节点验收。
- CUDA VJP 对 a/b/c/d 独立 Tensor 求梯度，完整累积父偶极子和两子偶极子的贡献。
  内部边界、N≤1、几何无效判定和非有限处理都继承原分支。
- K2/Kf 原 `shared.cu` 未改动。VJP 复用 prepared geometry 的全部 12 个字段、
  5 个距离、Sobol 点、importance weights、coupling、symmetrization 和归一化。
  `exp_difference`、`expm1` 和绝对 UV cut 判定保持原样；K2、Kf 和总和可独立反传。
- backward 在 block 共享内存中直接累积系数 VJP，再写入四个长度 Nr−1 的向量。
  不构造 Nr×Nr Jacobian，也不对每个初态节点重新演化。当前共享内存配置支持
  K1 至多 1473 个径向节点，覆盖所要求的 571 节点。
- `log(C2)` 使用解析单切向量链式法则，包括 K1 running coupling、生产 Bessel
  有理式/Chebyshev 近似及 K2/Kf coupling；没有参数有限差分。
  `scripts/generate_cuda_sources.py` 从未改动的物理源码生成 backward 所需表达式。
- 样条保留原 PyTorch Thomas forward。其 VJP 用 PyTorch 解同一个对称三对角系统，
  再传播回所有 N 节点；没有 CUDA 三次样条求解器。`log(0)` 修复是在取 log 前仅将
  非正的无效支路输入替换为 1，再由原 `where` 返回 −40，原 forward 定义保持不变。
- 内存控制使用逐步离散 RK2 adjoint：forward 保持原五次 RHS 的 trial，backward
  只重算接受解的全部 RK stage，直接向前一个状态返回 VJP，不截断快度方向梯度。
  固定步长同样采用逐步重算。`checkpoint_steps=False` 可保留完整图作对照。
  只支持一阶 backward；
  不支持对 r 网格、样本、采样适应过程和 RK 接受决策求导。

目前支持生产 native64 配置：`NLO_RESUM_DLOG_SLOG`、Balitsky/parent LO coupling、
smallest/parent resummation、smallest/parent NLO coupling、NF=0/3/4/5、active NF、
shared Sobol、symmetrization 和 1/4 placements。其他配置会明确拒绝，避免悄悄换公式。

## 重放与可微性边界

每个 epoch 保存原始 Sobol 点、importance edges 和 prepared geometry。每个接受步
保存 y、h、epoch 和输出边界。每个 autograd stage 保存实际使用的 prepared Tensor；
后续 importance retraining 不会改变先前 stage 的 backward。

```python
torch.save(result.replay, "integration.replay.pt")
plan = torch.load("integration.replay.pt", weights_only=False).to(r.device)
perturbed = solve_bk_differentiable(r, N0_perturbed, config, maxy, seed,
                                  replay=plan)
```

**自适应采样和接受步长不参与求导。** 重放时使用原有分支判定，UV cut、N=0/1
和阈值处本身是分段或不可微的。中心差分跨越这些分支，或固定步长不稳定，可能
不收敛；不能通过裁剪梯度、`nan_to_num`、修改物理核或抹掉失败记录来解决。
`scripts/diagnose_cut_masks.py` 可读取准确的 CUDA cut mask 和分支跳跃贡献，
仅供诊断，不参与训练 forward/backward。

## 测试和 benchmark

```bash
PYTHONPATH=src:.testdeps python -m pytest tests -q
PYTHONPATH=src python scripts/benchmark_gradients.py \
  --nodes 31 --maxy .2 --samples 100000 --output results/check.json
PYTHONPATH=src:. python scripts/run_large_acceptance.py \
  --samples 2048 100000 500000
python scripts/summarize_results.py
```

测试检查分项 forward/VJP、相同积分节点的 FP64 参考、多个中心差分尺度、3 个随机
方向、小 r/过渡/大 r 局部扰动、完整 RHS、RK step、完整演化、log(C2)、checkpoint、
生产自适应轨迹、UV cancellation、边界、NaN/Inf 和完整 571 初态节点的逐核梯度。
有限差分仅用于验收，不用于训练梯度。

每个 benchmark 保存 forward/backward 实际耗时、peak allocated/reserved GPU
memory、梯度、完整轨迹、重放、方向误差与轨迹差。大规模脚本先独立计时各个 Y，
再严格核对接受步长、importance grid 和轨迹前缀，允许同一组 ±扰动同时验证
Y=2/4/10。`timed_only` 表示尚未完成方向导数验收。

完整演化采用混合容差 `2e-6 + 5e-4*|方向导数|`，逐核参考使用更严的误差检查。
相对误差必须结合绝对误差阅读，特别是大 r 已接近饱和时的小响应。
`scripts/recheck_final_backend.py` 还要求最终实现的整条轨迹逐位一致、全初态梯度
向量吻合，并以新梯度重新核对每个保存的有限差分结果。`forward_kernel_parity.json`
记录原 CUDA 与 autograd 包装的逐位对照和成对 CUDA-event 时间。

正式模型训练、HERA 重拟合均未启动。神经网络示例、Filon 及 NLO DIS 梯度接入
的实际完成状态以验收记录为准。

GitHub 保留源码、测试、文档及 JSON/CSV/log 验收记录和诊断图。
大型 `results/**/*.pt` 轨迹与重放数据、`results/wheels/` 构建产物仅保存在本地，
不随 Git 上传。可按上述命令重新生成；构建 wheel 使用 `python -m pip wheel . --no-deps`，
CUDA 扩展仍在首次调用时针对本机编译。

新增实验性训练接口 `nlo_torch.spectral_refiner.DifferentiableBKSpectralLoss`：
一次真实 adaptive BK 演化至 Y=10，仅转换 Y=2、4、6、8、10 五个谱，
合并正性与严格递减 focused Loss 后执行一次 backward。
调用示例、三步实测和性能见 [LIGHTWEIGHT_BK_SPECTRAL_LOSS.md](LIGHTWEIGHT_BK_SPECTRAL_LOSS.md)。
这不改变原 `acceptance_gate` 的状态。
后续 [严格零伴随跳过](ZERO_ADJOINT_SKIPPING.md) 在同一轨迹上将实际重算的
checkpoint 从 57 降至 17；保留全部五个目标谱约束，历史 benchmark 不覆盖。
可选的 [RK stage cache](RK_STAGE_CACHING.md) 进一步复用 accepted forward 图，
backward 不再重算 RHS；默认仍保留原 checkpoint 模式。

## Filon 与 NLO DIS Tensor 接口

```python
from nlo_torch import (make_filon_plan, fourier_bessel_differentiable,
                       make_dis_replay, structure_function_differentiable)
from nlo_torch.dis.config import DISConfig, DISOrder

filon = make_filon_plan(r, k)  # 原默认 8192 panels / 24 moments / degree 5
F = fourier_bessel_differentiable(r, result.N[-1], k, plan=filon)

dis_config = DISConfig(order=DISOrder.NLO)
dis_plan = make_dis_replay(result, Q2, xbj, dis_config, x0=0.01, seed=22)
F2, _ = structure_function_differentiable(result, Q2, xbj, replay=dis_plan)
loss = F2.value + user_momentum_loss(F)
loss.backward()
```

Filon 保留原面板、Lobatto 节点、低频 GL 与高频 Hankel/球 Bessel moments、
log-N 插值阶数及小 r 延拓。SciPy 仅生成固定几何上的线性样条映射和 moments；
初态及演化振幅始终是连接计算图的 FP64 Tensor，不送入 NumPy。支持原 3/5/7 阶，
3 阶为 natural cubic，5/7 阶沿用原 not-a-knot 构造。r、k 不参与求导。

DIS 使用原 FP64 PyTorch massive LO/NLO impact factors、qqg 映射、tripole、
running coupling、rapidity freezing 和 UV subtraction。记录的是真实生产 GL/Vegas
节点、每次迭代的 importance weights、逆方差合并权重和插值饱和半径搜索结果，
后续在同一配置上重算已连接的振幅。采样适应、合并权重和半径搜索固定，误差条
保持为基线统计诊断；只对振幅表以及通过 BK 连到它的参数求导，运动学和 DIS
自身 coupling 配置固定。未实现 float32 DIS 自定义 CUDA kernels 的 backward。
两个 plan 都可用 `torch.save` 保存；加载后的 BK、Filon、DIS plan 均支持 `.to(device)`。

`tests/test_tensor_pipeline.py` 验证完整 Tensor 初态 → 真实 BK → Filon + NLO DIS
loss 的梯度和中心差分。`scripts/neural_initial_state_demo.py` 在全部指定 solver
case 通过后才执行真实网络演示，检查每个参数张量和三个参数空间方向；最后一层
具有 Nr 个独立 bias，未采用低维初态形状参数。示例只进行一次 backward 和验证，
没有 optimizer、正式训练或数据拟合。

```bash
PYTHONPATH=src python scripts/neural_initial_state_demo.py --gate-status
PYTHONPATH=src python scripts/neural_initial_state_demo.py
```
