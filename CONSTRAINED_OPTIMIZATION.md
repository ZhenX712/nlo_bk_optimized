# Constrained restoration 验证（experimental）

实际接受更新 **3** 次；运行状态 `completed_requested_updates`。完整谱物理验收通过：**False**。原 acceptance_gate 未修改。

主预算负谱 Loss 改善 3.188494%，仍有 298 个负谱点、1660 个全快度严格递减违规；属于部分恢复。

起点为原始归档 `/home/a/xie/nlobk_formal/3phase_gamma_flexible/results/archive/smooth_y0_old_emulator_seed_22`，未使用上一轮优化初态。固定 C²=0.77971565338098747，571 个径向点、8002 个正式动量点，Y=0…2（11 个输出切片）。精确 N=1 的四点与最小半径节点固定，共 566 个独立 FP64 logits。

## 高预算梯度与数值诊断

| MC | 全快度负谱 Loss | 最小谱值 | 负谱点 | logits 梯度范数 | 与 100k 正性梯度 cosine |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 0 | 2.37078978315e-09 | 0 | 0 | None |
| 100000 | 0.0273196382037 | -0.000208814042895 | 301 | 2.934336199 | 1.0 |
| 500000 | 0.027019785208 | -0.000206569812536 | 301 | 2.925054104 | 0.9999469184712426 |

2048 点未复现负谱，其正性梯度严格为零，未用于任何 restoration 更新。100000/500000 点梯度方向相近，但这不等于全物理通过。各分量（全快度、Y=2、最坏负谱区间、Y=0 严格递减、演化后递减）梯度、预测下降和完整 cosine 见 `gradient_comparisons.csv`、`gradient_cosines.json`。Y=0 递减违规 Loss 与梯度为零；最近的已满足约束梯度另存，供保护投影。

真实物理初态 MC=100000/seed=7 的方向导数：解析值 -2.9343361990331。85 个 RK stage（17 个接受步的五个 stage）均记录。固定采样、importance grid 和接受步长时，两种步长的动态 UV mask、冻结 UV、冻结 UV+其他振幅分支检查全部通过：True。

这只证明该初态、该方向和该重放配置的局部一致性；并未解除历史 production dynamic acceptance_gate 的失败。采样自适应、RK 接受/拒绝选择和 cut 分支切换不参与求导；候选使用重新运行 importance adaptation 与 adaptive RK2 的真实 forward 检验。

## 原定义与约束投影

正性 floor=1e-12、严格递减归一化 margin=1e-4，均沿用正式定义。每个相邻 k 区间均检查，包含五个动量分区的交界。原正式单调性仅覆盖 Y=0；原正式正性重点范围为 Y=0 全 k、Y=2/4 的 1<k<10，以及 Y=8/10 的 k≥20。本实验另外报告 Y≤2 的所有输出快度、全 k 的正性及严格递减，不将其冒充原正式范围。

初始谱条件与 N 单调性可行，但 γ 非增已有 969 个数值违规，最大 γ′=4.07784814059e-12，原阈值 1e-12 保持。γ cap=.98、γ≥−1e-12、small-r γ(0.001)≥.5、固定边界均独立检查。γ 定义为同一五次 log-N 样条的 0.5 dlogN/dlogr，12001 点（原验证范围 1e-5…1e3），并用独立 SciPy 五次样条复核。原网络的连续结构证书不能直接继承给自由网格；此处为同定义的有限网格审计。

QP 在完整 566 维 logits 中采用 Goldfarb–Idnani active set，目标保留高预算负谱负梯度，带 L2 trust region。只对工作集初态约束计算 VJP，全约束 JVP 分离遗漏行；初态约束不触发 BK backward。已满足的每个不等式均保护，初始违规族要求最大违规与 focused penalty 均改善。QP 内部取数值向内缓冲，最后用未放宽的正式阈值审计，不裁剪梯度或掩盖 NaN。

独立原生 SciPy 五次样条在原始初态上的 γ′ 最大值为 1.02318153949e-11，违规 1627 点。中心化恒等基与原生求解在这些近零二阶导数上有 FP64 求和差异；最终候选同时通过两种实现的原阈值审计，未将差异用作放宽。

## 实际更新

| 更新 | Loss 前→后 | 预测/实际下降 | 负谱点 前→后 | 最小谱值 | 初态全部约束通过 | 交叉验证通过 |
| ---: | --- | --- | --- | ---: | --- | --- |
| 1 | 0.0273196382 → 0.02702723314 | 0.00029339584 / 0.00029240506 | 301 → 300 | -0.0002079431051 | True | True |
| 2 | 0.02702723314 → 0.02673687902 | 0.00029134243 / 0.00029035412 | 300 → 299 | -0.0002070723531 | True | True |
| 3 | 0.02673687902 → 0.0264485532 | 0.0002893112 / 0.00028832581 | 299 → 298 | -0.0002062017317 | True | True |

已接受候选的精确 replay 下降复核：3 条。
- 更新 1：预测下降 0.000293395840382，replay 下降 0.000292407710617，fresh 动态下降 0.000292405063095。
  投影方向 FD 残差 -2.67241486718e-08，严格检查 True；fresh repeat 逐点一致 True。
  γ′ 全部分段极值检查最大值 1.09041485638e-13，阈值 1e-12，通过 True。
- 更新 2：预测下降 0.000291342431054，replay 下降 0.000290354898599，fresh 动态下降 0.000290354121923。
  γ′ 全部分段极值检查最大值 1.09041485638e-13，阈值 1e-12，通过 True。
- 更新 3：预测下降 0.00028931119751，replay 下降 0.000288324124188，fresh 动态下降 0.000288325815。
  γ′ 全部分段极值检查最大值 1.09041485638e-13，阈值 1e-12，通过 True。

更新后初态的真实 VJP 已保存 3 份：前两步与下一步 before 状态逐点相同，复用其实际 VJP；末步独立执行高预算 replay forward/backward。`accepted.pt` 中 gradient_N0 是该步的更新前梯度，`after_gradients.pt` / portable NPZ 是更新后初态的梯度。

同样 trust radius 的原始方向造成 Y=0 严格递减违规 30 处；QP 投影后为 0 处。原始方向未经 BK 候选接受；该对照只执行便宜初态审计。

候选先通过便宜的 Y=0 Filon/γ 审计，再用独立正式 Gauss24/40 复核，通过后才执行高预算 BK。接受要求 focused 目标、最大归一化违规与最小谱值均真实改善，积分违规不增、负谱点数不增；点数未减少只标记部分改善。全快度递减违规、floor 计数与各快度负谱量保存在 `per_rapidity.csv`，所有拒绝与 QP 冲突保留。

| 更新 | MC / seed | Loss 前→后 | 负谱点 前→后 | 真实 forward 改善 | 独立正式积分改善 | 类型 |
| ---: | --- | --- | --- | --- | --- | --- |
| 1 | 100000 / 59 | 0.0321163213 → 0.0317913354 | 319 → 318 | True | True | 深度及点数改善 |
| 1 | 500000 / 7 | 0.0270197852 → 0.0267283181 | 301 → 300 | True | True | 深度及点数改善 |
| 1 | 500000 / 59 | 0.0266451881 → 0.0263554498 | 301 → 300 | True | True | 深度及点数改善 |
| 2 | 100000 / 59 | 0.0317913354 → 0.0314683732 | 318 → 317 | True | True | 深度及点数改善 |
| 2 | 500000 / 7 | 0.0267283181 → 0.0264389114 | 300 → 300 | True | True | 部分改善：仅深度 |
| 2 | 500000 / 59 | 0.0263554498 → 0.0260677483 | 300 → 297 | True | True | 深度及点数改善 |
| 3 | 100000 / 59 | 0.0314683732 → 0.0311474816 | 317 → 316 | True | True | 深度及点数改善 |
| 3 | 500000 / 7 | 0.0264389114 → 0.0261515446 | 300 → 298 | True | True | 深度及点数改善 |
| 3 | 500000 / 59 | 0.0260677483 → 0.0257820913 | 297 → 297 | True | True | 部分改善：仅深度 |

## 失败、限制和未完成

- 原实验与 acceptance_gate 未改动；没有重新开发 CUDA backward、修改 UV cut、核、边界、积分数值定义。没有正式神经网络训练、Emulator 调用、HERA 拟合或 C² 联合优化。
- 前期新约束几何的非局部数值误差已定位并修复为局部中心化的原五次样条恒等基；与独立 SciPy 导数、尾部梯度局部性测试一致。错误几何未产生接受更新，源码及失败日志保存在 failed_geometry_v0/。
- SLSQP 与 OSQP 对近相关 γ 约束未能给出足够可靠的工作集解，失败源码/进度分别保留在 failed_slsqp_v1/、failed_osqp_v1/。这些数值失败没有被宣称为原物理约束不可行；Goldfarb–Idnani 解仍须逐条非线性审计。
- 全网格验收是有限 r/k/输出 Y 网格上的结果，非连续域证明。独立正式 Gauss24/40 用于复核 Filon 定义；积分误差差异保存在每条 record.json。
- 高预算优化仍限 Ymax=2；没有扩展到 Y=4/10。负谱未全部消失、严格递减未全部满足时，均不宣称完整物理成功。
- 首次候选保存报告时发生重复 experimental 字段错误；真实轨迹和 replay 已保存，修复后重放使用该轨迹恢复正式积分审计。原异常与运行记录保留；首次丢失的时间/显存通过独立 fresh repeat 实测补齐，不用估计值填充。
- `performance.csv` 与各 analysis.json 保存实测运行时间、峰值显存和积分一致性。部分运行与独立方向诊断/回归测试并行，时间包含资源竞争，不能解释为隔离环境性能基准。
- 本次优化进程未单独记录历史 QP wall time；另外对每步相同输入/梯度的完整 QP 做了独立计时重放，保存方向逐点一致性、初态约束及时间/显存。独立重放计时不伪称历史原始计时。BK forward/backward、正式积分、replay 的实际时间/显存均有记录。

| QP 更新重放 | wall time (s) | 峰值 MiB | 方向逐点一致 | 原初态约束通过 |
| ---: | ---: | ---: | --- | --- |
| 1 | 6.532 | 4352.229 | True | True |
| 2 | 17.264 | 4352.237 | True | True |
| 3 | 15.216 | 4352.237 | True | True |

`tests_full.log`: 48 passed in 50.86s

`tests_full_final.log`: 49 passed in 87.79s (0:01:27)

`tests_new.log`: 7 passed in 1.58s

`tests_new_final.log`: 7 passed in 1.48s

本次主优化进程 wall time：2204.81 秒（Linux process start tick 到退出观测，分辨率约 0.25 秒，包含并行诊断竞争）。环境：`{'python': '3.12.13', 'torch': '2.14.1', 'numpy': '2.5.4', 'scipy': '1.18.0', 'quadprog': '0.1.14'}`。

## 复现与产物

使用 `pip install -e ".[dev,plots,restoration]"`。以下为本次入口；完整重跑请给所有命令添加相同的新 `--output` 目录，程序拒绝覆盖已有 restoration 历史。依次运行：

```bash
PYTHONPATH=src python scripts/constrained_initial_state_optimization.py --analyze-budget 100000
PYTHONPATH=src python scripts/constrained_initial_state_optimization.py --analyze-budget 2048
PYTHONPATH=src python scripts/constrained_initial_state_optimization.py --analyze-budget 500000
PYTHONPATH=src python scripts/validate_constrained_directions.py
PYTHONPATH=src python scripts/constrained_initial_state_optimization.py --optimize --updates 3
PYTHONPATH=src python scripts/verify_constrained_candidates.py
PYTHONPATH=src python scripts/verify_constrained_candidates.py --complete-after-gradients
PYTHONPATH=src python scripts/verify_constrained_candidates.py --benchmark-projections
PYTHONPATH=src python scripts/report_constrained_optimization.py
```

实验路径 `results/constrained_gradient_optimization/`，输入 provenance、原始 FP64 CSV、完整梯度、N0、NrY、谱、replay、接受步长、QP 冲突、时间与显存均保存。较大的 .pt 文件按原 gitignore 留在本地；CSV/JSON/NPZ/日志/图表随分支保存，portable NPZ 包含完整梯度和状态。旧实验缓存与正式 Filon plan 存在时只读复用；新机器没有二进制缓存时会从已归档 CSV 建立真实基准轨迹和 Filon plan，不调用原网络。

图表：[all_rapidity_spectra](results/constrained_gradient_optimization/figures/all_rapidity_spectra.png), [gamma_restoration](results/constrained_gradient_optimization/figures/gamma_restoration.png), [gradient_cosines](results/constrained_gradient_optimization/figures/gradient_cosines.png), [gradient_radial](results/constrained_gradient_optimization/figures/gradient_radial.png), [initial_and_delta](results/constrained_gradient_optimization/figures/initial_and_delta.png), [initial_constraint_protection](results/constrained_gradient_optimization/figures/initial_constraint_protection.png), [loss_and_cross_validation](results/constrained_gradient_optimization/figures/loss_and_cross_validation.png), [per_rapidity_violations](results/constrained_gradient_optimization/figures/per_rapidity_violations.png), [raw_and_projected](results/constrained_gradient_optimization/figures/raw_and_projected.png), [worst_negative_interval](results/constrained_gradient_optimization/figures/worst_negative_interval.png)

<!-- RADIAL_ATTRIBUTION_START -->
## 受约束更新的径向贡献

原始至最终更新的 |G δN0| 中，90.558% 集中在原生节点 r=1.199–3.702 GeV⁻¹；贡献峰值 r=2.9764，原始 |G| 峰值 r=0.0038389。因此当前可行下降主要由稀薄侧到过渡起点的形状变化实现，不能仅依据原始梯度峰值判定控制区域。

![共享对数径向轴的五联图](results/constrained_gradient_optimization/radial_attribution/five_radial_fields.png)

[完整径向分析与分区表](RADIAL_ATTRIBUTION.md)。这是当前更新的局部贡献诊断，不是负谱起因的因果证明；完整谱物理验收状态不变。
<!-- RADIAL_ATTRIBUTION_END -->
