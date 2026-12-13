# 数值条件与可行余量恢复（experimental）

**主线从第 36 步连续接受五次更新至第 41 步。** 通过重新分配初态谱形余量，物理振幅半径由 6.56×10⁻¹⁰ 恢复至 2.149×10⁻⁵。主预算联合正性目标从 0.0174999964 降至 0.0126939397，下降 27.46%。负谱点从 409 减至 352。中快度正性、全快度严格递减和历史严格梯度验收仍未通过。

- [高 k 差分、误差来源与 MPFR 收敛](HIGH_K_PRECISION_VALIDATION.md)
- [内部余量、对照、连续 γ′ 与 KKT](FEASIBILITY_MARGIN_RESTORATION.md)
- [五步动态恢复、四组数据与 399 点独立分支](CONTINUED_POSITIVITY_RESTORATION.md)
- [正式窗口和额外全快度检查](LONG_RAPIDITY_VALIDATION.md)
- [运行与恢复命令](results/numerical_margin_restoration/REPRODUCE.md) · [文件清单](CHANGES.md)

## 起点与证据

基线为 be2186f75804e3bfdd99a05f399a1c3f10161d43。独立复制第 36 步完整本机检查点和双 seed 长轨迹，逐个核对 73 个文件。封存程序遇到已有封存目录只执行校验。该版本在原正式谱窗口通过，全快度正性与严格递减均未通过，HERA 未重新拟合，历史 production dynamic 梯度 gate 未通过。

[封存清单](results/numerical_margin_restoration/formal-window-passed/manifest.json) 的 SHA256 为 `7d091261070502cba4e0f2ca49702e97098c1bf516f1dd6aa84e79e92e6c7e53`。[可移植初态](results/numerical_margin_restoration/formal-window-passed/step36.npz) 包含 C²、r、k、N₀、logits、固定掩码和更新后的两种梯度。各步 candidate.npz 的梯度对应更新前，更新后梯度在各自的 gradients/joint.npz。第 36 步 sealed 副本不接收任何新增搜索结果。

## 为什么能恢复

第 36 步连续五次在同一高 k 区间被 Gauss40 拒绝，完整多精度确认该区间五次均满足递减。该处极小相邻差来自强振荡相消，主要误差来自 kr 和半径节点的舍入。补偿或精确累加已舍入的 FP64 项无法单独解决。第 34 与 35 步也有真实的局部递减违规，γ′ 网格间极值仍会约束可行方向。不能把所有失败都归因于数值误差。

保留原积分与验收，按历史估计的数值偏移和步长相关非线性误差重新构造向内保护行。在相同有效半径下，旧的单行保护导致原 Gauss40 残差 +0.001437，新方向降至 −0.009019，几乎不损失预测下降。工作集满行秩，五次 ρ 介于 0.965 和 1.001 之间。该结果说明先前的停滞具有局部数值原因，未证明更大半径或任意初态都可行。

## 验收边界

全部五步均使用固定 C²=0.77971565338098747 和原 566 个自由度。真实 BK 共完成 20 条新的 Y≤3 动态轨迹，独立 Gauss24/40 与原 Filon 共 60 套谱，主线初筛失败、动态拒绝和中断均为 0。另有一个旧保护行诊断明确失败并保留，399 点独立分支及其后续投影都未并入主线。所有已接受态的 Y=0、2 正式短窗口、Y=2 与 3 全 k 正性、Y≤1 的严格递减保护均通过。Y=1.2、1.4 的回升只部分改善。长轨迹仅对第 36 步、独立 399 点候选和第 41 步检查，不能把 Y=4、8、10 的结果推及第 37–40 步。

[历史验收](VALIDATION.md) 仍保留 571 点、MC=100000、Y=2/4/10 的 production dynamic failed 和 500000 点对应 timed_only。本轮检查局部谱差与真实方向预测，未重判历史 gate。未对采样适应或步长选择求导，未进行 Y>3 反传。没有修改生产 CUDA、UV cut、正式数值定义、边界、floor 或 margin，没有使用神经网络、Emulator、联合 C² 优化或 HERA 拟合。

## 长快度与运行核对

第 36 步、399 点独立对照和第 41 步在 MC=500000、seed 7/59 下均通过原正式窗口。第 41 步 51 个切片全 k 严格违规分别为 3066、3064，全谱负值分别为 344、342。相对第 36 步逐点比较没有增加任何新的负谱、低于 floor、回升或严格违规。仍有 Y=3.2 和 3.4 的谱形问题。

从封存完成至最终离线核验约 4745 秒，约 79 分钟。期间部分任务并行，下表各项计时不能直接相加。主线投影单进程峰值约 4.85 GiB，不包括其他进程和缓存池。

| 项目 | 实际秒 |
|---|---:|
| 主线工作集 QP | 83.7 |
| 初态约束及初筛 Gauss24/40 | 0.24 + 53.2 |
| 新候选局部多精度复核 | 89.7 |
| 20 条动态短轨迹 | 1716.4 |
| 短轨迹独立积分 | 364.6 |
| 主线联合 VJP 与低快度保护 VJP | 506.8 + 1216.6 |
| 399 分支联合 VJP 与保护 VJP | 171.0 + 364.0 |
| 两分支额外 replay | 181.3 |
| 四条长快度扩展与原积分 | 1106.3 |

[完整事件](results/numerical_margin_restoration/performance/events.jsonl) · [计时表](results/numerical_margin_restoration/analysis/timing.json) · [采样索引](results/numerical_margin_restoration/analysis/sampling.json) · [CPU 独立核验](results/numerical_margin_restoration/analysis/verified.json) · [86 项测试通过](results/numerical_margin_restoration/performance/tests_full.log)

第 36 步封存目录通过独立哈希检查。第 37–41 步和控制分支核对了 24 份 replay、4 类 Sobol 样本库及各自的更新后梯度。另有 [635 份可移植文件](results/numerical_margin_restoration/SHA256SUMS) 和 [78 份本地 PyTorch 文件](results/numerical_margin_restoration/SHA256SUMS.local) 的 SHA256 清单。按仓库原约定，大型 .pt 保留在本机，不包含在 Git 中。
