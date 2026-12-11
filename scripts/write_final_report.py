"""Write the reviewable implementation/acceptance report from stored evidence."""
import hashlib
import json
from pathlib import Path
import re
import sys

from scripts.neural_initial_state_demo import acceptance_gate,required_case_files
from nlo_torch.bk.autograd_kernels import BACKWARD_VERSION

root=Path(__file__).resolve().parents[1]
pending=acceptance_gate(root)
rows=[]
for name in required_case_files():
    path=root/'results'/name
    d=json.loads(path.read_text()) if path.exists() else {}
    rows.append(dict(file=name,status=d.get('status','missing'),
        directions=len(d.get('directions',[])),final_backend=d.get('current_backend_recheck',{}).get('passed',False)))
original=json.loads((root/'results/production_sha256.json').read_text())
original_files={str(p.relative_to(root)) for p in (root/'torch_nlo_clean').rglob('*') if p.is_file()}
untouched=original_files==set(original) and all(hashlib.sha256((root/p).read_bytes()).hexdigest()==h for p,h in original.items())
source={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in ('src','scripts','tests') for p in sorted((root/folder).rglob('*'))
        if p.is_file() and p.suffix in {'.py','.cu','.cuh'}}
tests={}
for name in ('pytest_final.log','pytest_dis_final.log','pytest_tensor_pipeline.log','pytest_adjoint.log'):
    path=root/'results'/name
    if path.exists():
        tests[name]=re.findall(r'\d+ passed[^\n]*',path.read_text())[-1:]
manifest=dict(backward_version=BACKWARD_VERSION,production_directory_untouched=untouched,
              python=sys.version,source_sha256=source,acceptance_cases=rows,pending=pending,test_logs=tests)
(root/'results/implementation_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
status='指定 solver 案例和最终后端复检均通过' if not pending else '严格验收尚未全部通过，神经网络演示保持阻止执行'
text=f'''# 实现与验收报告

**整体状态：{status}。**

生产目录 `torch_nlo_clean/` 内容和文件清单核对：{'未修改' if untouched else '检查失败'}。
实现位于独立 `src/nlo_torch/`，完整改动清单见 [CHANGES.md](CHANGES.md)。
最终 backward 版本：`{BACKWARD_VERSION}`。

## 已实现

- FP64 Tensor 初态接口，完整径向节点自由度；原始 forward 核源码和数值公式保留。
- K1、K2、Kf 对独立样条系数的解析 CUDA VJP；PyTorch 三对角样条求解 VJP。
- 固定 RK2、原生产自适应 RK2 的接受记录和重放、逐步离散 adjoint，无快度截断。
- log(C2) running coupling、Bessel resummation、K2/Kf coupling 的解析链式梯度。
- 与原 Filon 定义一致的 Tensor 变换、真实 massive NLO DIS 的固定 quadrature 梯度接口。
- 核、RHS、RK、全轨迹、边界和 UV cancellation 测试；完整 Tensor 初态到 BK/Filon/DIS loss 的端到端检验。
- 所有采样点、importance grid、接受步长、轨迹、梯度、时间和显存记录均保存在 `results/`。

## 验收

原始 forward/CUDA event 对照见 `results/forward_kernel_parity.json`。K1 与 K2/Kf
均逐位一致；当前机器的成对中位时间比约为 0.965、0.992，存在并发负载，不作为加速承诺。

完整性能、绝对/相对梯度误差与轨迹误差见 [VALIDATION.md](VALIDATION.md)
和 `results/acceptance_summary.csv`。每个主案例实际状态如下：

| 原始记录 | 状态 | 方向数 | 最终后端复检 |
|---|---|---:|---|
'''
for row in rows:
    text+=f"| [{row['file']}](results/{row['file']}) | {row['status']} | {row['directions']} | {'通过' if row['final_backend'] else '未完成/未通过'} |\n"
text+='''
## 本次中断时的状态

所有指定规模和预算的 forward/backward 测量均已保存。500000 点的最后一组
完整方向导数复检在有意中断时未完成，当前没有该任务的后台进程；对应案例保持
`timed_only`。这不是梯度验收通过。可用以下命令只恢复该预算的方向复检：

```bash
PYTHONPATH=src:. python scripts/run_large_acceptance.py --samples 500000 --validate-only --eps .00001
```

实际中断状态见 `results/interruption_status.json`。100000 点已有的严格验收失败
不会因中断或其他测试通过而被覆盖。

## 未消除的限制

原始 UV cut 是不连续判定。100000 点案例出现中心差分跨 cut 的失败；初态诊断
中约 99.3% 的相应 K2 差异可由确切 CUDA mask 跳变解释。相邻小 ε 的全轨迹复检
也未全部一致。原因、数值和图见 [NUMERICAL_FINDINGS.md](NUMERICAL_FINDINGS.md)。
失败不会因“backward 能运行”改为通过，也没有改核、平滑 cut、截断梯度或使用
`nan_to_num`。这是当前严格验收的实际限制，不能宣称任意初态下的全域光滑可微。

梯度是固定采样适应、固定接受步长以及当前边界/cut 分支下的一阶离散 VJP。
不支持二阶导数、对径向网格求导、未实现的原生产配置或 float32 DIS CUDA backward。
DIS 运动学、其自身 coupling 配置、合并权重及插值截断搜索固定。

`scripts/neural_initial_state_demo.py` 提供完整网格输出网络、真实 BK、Filon 与 NLO DIS
loss 的演示和参数空间检验，只有全部指定案例通过后才执行。正式模型训练、HERA
重拟合均未启动。安装方法和接口见 [README.md](README.md)，可安装 wheel 在
`results/wheels/`；源码与原生产版本 SHA256 保存在 `results/implementation_manifest.json`
及 `results/production_sha256.json`。
'''
(root/'REPORT.md').write_text(text)
print(json.dumps(dict(production_untouched=untouched,pending=len(pending),status=status),ensure_ascii=False))
