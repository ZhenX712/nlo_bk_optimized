# 数值条件和可行余量实验的复现与恢复

基线为 be2186f75804e3bfdd99a05f399a1c3f10161d43，所有命令从仓库根目录执行。本轮脚本仅供实验。生产核、UV cut、正式积分实现和历史梯度 gate 保持原样。需安装项目和 restoration、precision、plots、dev 可选依赖，Linux 上另需 g++、原 CUDA 环境、原归档及本机的完整历史 .pt 文件。Git 保留结果数组和散列清单，完整 replay、Filon 计划和 PyTorch 检查点按仓库约定只保存在工作区。离线表格与曲线可在没有 GPU 的情况下阅读。

本机环境如下。

```bash
cd /home/a/xie/nlo_bk_optimized_autograd
export PATH=/home/a/xie/nlo-bk/nlo_bk_cluster_clean/.venv/bin:$PATH
export PYTHONPATH=src:.testdeps:scripts
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TORCH_CUDA_ARCH_LIST=12.0
export Q=results/numerical_margin_restoration
mkdir -p "$Q/performance"
```

先核验封存，再作 CPU 筛查与局部完整多精度计算。numerical_archive.py 只在目录不存在时建立独立副本。已有目录不重写。若完整性检查失败，保留原目录并从可信备份核对源文件。本次实验使用 gmpy2 2.3.2，MPFR 版本保存在各 mp 文件内。

```bash
python scripts/numerical_archive.py
python scripts/numerical_screen.py
python scripts/numerical_mp.py
python scripts/numerical_calibration.py
python scripts/numerical_extra.py
python scripts/numerical_accumulate.py
python scripts/numerical_precision_report.py
python scripts/numerical_vjp.py
```

calibration 只使用真实初态和 Filon 的 JVP，不演化 BK。已有多精度面板结果按阶数、精度和来源复用。脚本针对这批固定档案，若改变输入，应使用新的结果目录。执行数值实验需使用未修改的正式谱政策、独立积分和同一初态来源。

以下为工作区内的恢复命令。通过步骤编号恢复，已完成的 QP、候选、正式积分、配置和更新后梯度均复用。跨进程丢失的计算图只按原 replay 重建并检查逐位一致。单独 399 点控制的第 34 步编号属于从 33 分出的对照，不计入主线。

```bash
python -u scripts/numerical_run.py prepare >> "$Q/performance/prepare.log" 2>&1
python -u scripts/numerical_run.py independent >> "$Q/performance/independent.log" 2>&1
python -u scripts/numerical_long.py "$Q/independent399" independent399 >> "$Q/performance/long399.log" 2>&1
python -u scripts/numerical_search.py --through 41 >> "$Q/performance/search.log" 2>&1
python -u scripts/numerical_control.py legacy36
python -u scripts/numerical_control_mp.py legacy36
python -u scripts/numerical_control.py independent399
python -u scripts/numerical_control_mp.py independent399
```

控制提议仅检查初态与局部多精度，不作接受更新。主线候选有完整四组动态检查前保持 provisional。若某次运行被中断，先保留日志，核对 events.jsonl，再执行相同命令。若发生未被程序捕获的强制终止，最后的未完成目录仍须核实。后续长快度运行只从已接受状态中选取最后一项。

```bash
ticket=$(find "$Q/branches/main/accepted" -name 'step_*.json' | sort | tail -n 1)
source_dir=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["source"])' "$ticket")
python -u scripts/numerical_long.py "$source_dir" "$(basename "$ticket" .json)" >> "$Q/performance/long_final.log" 2>&1
python scripts/verify_numerical_margin.py --final
python scripts/numerical_analysis.py
python scripts/numerical_limits.py
python scripts/numerical_figures.py
python scripts/numerical_inventory.py
sha256sum --check --quiet "$Q/SHA256SUMS"
sha256sum --check --quiet "$Q/SHA256SUMS.local"
python -m pytest -q
```

长快度续算使用各自 MC=500000 的精确 Y≤2.8 前缀，重建下一步步长，保留 importance grid 和 epoch，按原动态条件计算至 Ymax=10。多精度复核存在可疑符号时会额外拒绝，不能代替原始积分通过的要求。所有运行时间来自本机实际计时，GPU 共用时阶段时长存在重叠。
