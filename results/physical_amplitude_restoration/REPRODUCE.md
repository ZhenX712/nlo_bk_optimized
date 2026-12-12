# 物理振幅实验的检查点与恢复（experimental）

所有路径以仓库为起点。基线指向原第 23 步的已接受提议，详见 [确认记录](baseline/confirmation.json)。禁止用早期归档或度量诊断替换缺失的检查点。原始归档用于恢复相同参数化的锚点、约束和 Filon 几何。

## 当前工作区

运行时需保留原工作区的本地 PyTorch 对象、正式输入文件、环境和 CUDA 扩展。分支按项目惯例不提交大型 .pt 文件。Git 中包含逐步数组、步长、采样网格、梯度、QP、哈希、报告和记录。仅从 Git 克隆可以检查已提交数值，不能凭空补出本机运行时缓存。

```bash
cd /home/a/xie/nlo_bk_optimized_autograd
export PATH="/home/a/xie/nlo-bk/nlo_bk_cluster_clean/.venv/bin:$PATH"
export PYTHONPATH=src:.testdeps:scripts
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TORCH_CUDA_ARCH_LIST=12.0
export P=results/physical_amplitude_restoration
python -m pytest -q
```

## 继续未完成的运行

在同一结果树下，已接受的更新会按索引和实际 parent 跳过。每个 checkpoint 位于 accepted/step_NN.json 所指的 source 目录。每个目录的 accepted.pt 是更新后状态，gradients/joint.npz 为更新后真实梯度，candidate.npz 中的 gradient_N0、gradient_logits 为提议时梯度。每个 mc... 子目录中保存 state.pt、replay.pt、state.npz、formal_spectra.npz、record.json 和 audit.json。验收看 validation.json 和 acceptance.json。未完成的动态复核不得提升为接受。

```bash
python scripts/physical_amplitude.py
python scripts/physical_edges.py
python scripts/physical_search.py A --through 26
python scripts/physical_search.py B --through 26
for branch in A_relative A_adaptive B_relative B_adaptive
do
  python scripts/physical_protocols.py "$branch"
done
python scripts/physical_comparison.py
```

[selection.json](selection.json) 记录三组实测对照及选择依据。该文件已存在时不要再次创建。只有对一个新的独立实验，在六条路径均完成后才使用下列选择命令。新运行应根据实测结果判断。

```bash
python scripts/physical_comparison.py --select B_adaptive --rationale 'Measured independent trust region comparison'
```

常规续跑从已选第 26 步开始，参数 10 表示从该起点算起的总新增次数。在原搜索完整耗尽一次的记录下，直接使用保护行恢复入口。以下分支适用于当前已保存的实验。

```bash
if test -f "$P/branches/selected/recovery.json"
then
  python scripts/physical_recovery.py
else
  python scripts/physical_protocols.py selected --steps 10
fi
```

实际第 35 步首次搜索在 14 个拒绝后退出，原记录在 [selected.log](performance/selected.log)。此前从第 33 步做了额外的 Y=0 保护行对照，保持主线的第 34 步不变。重现这一故障处理时，先运行下列独立检查，再在旧步确实穷尽且对照经过四组复核时运行恢复命令。该入口不允许绕过未复核更新。

```bash
python scripts/physical_failures.py
python scripts/physical_inward.py
python scripts/physical_recovery.py
```

第 35 步首次恢复的起点、半径、支持行证据及试次编号见 [recovery.json](branches/selected/recovery.json)。新方向保留原先的控制器和所有验收，只用更强的初态线性保护行。中断、拒绝和接受分开存档。重复诊断会追加事件并可能更新计时，封存的总耗时对应首次实验结束时的记录。

## 诊断、磁盘审计和图表

```bash
python scripts/physical_diagnostics.py seed
python scripts/physical_diagnostics.py damping
python scripts/physical_diagnostics.py direction B 24
python scripts/physical_diagnostics.py direction B 26
python scripts/physical_diagnostics.py direction B_adaptive 26
python scripts/physical_diagnostics.py direction B_relative 24
python scripts/physical_diagnostics.py direction selected 29
for eps in 0.01 0.005
do
  python scripts/physical_diagnostics.py direction selected 29 --eps "$eps" --replay-only
done
python scripts/physical_replay_analysis.py
python scripts/physical_gauss_audit.py
python scripts/physical_diagnostics.py mechanism B 24
python scripts/physical_diagnostics.py mechanism B_adaptive 26
python scripts/physical_long.py baseline A B B_relative B_adaptive selected
python scripts/physical_attribution.py
python scripts/physical_failures.py
python scripts/verify_physical_amplitude.py
python scripts/physical_comparison.py
python scripts/physical_ledger.py
python scripts/physical_figures.py
```

实际运行只对第 29 步 ε=0.02 额外执行了 110 个 RK stage 的 mask 捕获及冻结重放。两个更小尺度仅用普通固定步长和积分配置 replay 分析差分收敛。首次运行时 A 和 B 在一块 GPU 上并行，分支后处理独立进行。库中的早期失败提议记录了追加峰两侧支持行和网格间极值探针以前的搜索。最终代码会直接应用已有的支持行策略，空目录从头运行不应预期逐个重复开发期中断。旧的历史物理代码、配置和验收门保持原样。
