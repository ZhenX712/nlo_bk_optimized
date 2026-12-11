"""Generate an honest machine-readable and Markdown acceptance ledger."""
import csv
import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo


ROOT=Path(__file__).resolve().parents[1]
rows=[]
for path in sorted((ROOT/'results').glob('*.json')):
    data=json.loads(path.read_text())
    if not isinstance(data,dict) or not {'nodes','maxy','samples','method'}.issubset(data):
        continue
    errors=[e['relative_error'] for d in data.get('directions',[]) for e in d.get('estimates',[])]
    absolute=[e['abs_error'] for d in data.get('directions',[]) for e in d.get('estimates',[])]
    rows.append(dict(file=path.name,nodes=data['nodes'],Y=data['maxy'],samples=data['samples'],
        method=data['method'],amplitude_scale=data.get('amplitude_scale',.8),status=data['status'],
        forward_s=data.get('forward_s'),backward_s=data.get('backward_s'),
        peak_MiB=data.get('peak_allocated_bytes',0)/2**20,
        trajectory_max_abs=data.get('trajectory_max_abs'),
        max_FD_relative_error=max(errors) if errors else None,
        max_FD_absolute_error=max(absolute) if absolute else None,
        directions=len(data.get('directions',[])),
        final_backend_verified=data.get('current_backend_recheck',{}).get('passed',False)))
with (ROOT/'results/acceptance_summary.csv').open('w') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
summary=dict(generated=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),cases=rows)
(ROOT/'results/acceptance_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
def fmt(value):
    return '—' if value is None else f'{value:.4g}'
text='''# 验收实测记录

此表由 `scripts/summarize_results.py` 从原始 JSON 生成。`timed_only` 和
`running` 不代表梯度验收通过。每个 JSON 保留方向、epsilon、解析导数、中心差分、
绝对/相对误差、接受步长及 importance grid 指纹；同名 `.pt` 保存完整采样重放和轨迹。
GPU 为 RTX 5080，部分早期测量与其他验证进程并发，时间是实际观察值，不是独占性能承诺。
早期记录可能使用逐操作样条反传；最终样条 VJP 的确认以测试及重放复检记录为准。
完整演化方向检验使用 `abs_error <= 2e-6 + 5e-4*abs(analytic)`；因此接近零的
方向导数可能有更大的相对误差，必须同时查看 JSON/CSV 中的绝对误差。
逐核 PyTorch 参考的容差更严，见测试代码。所有早期失败均保留。

| 原始记录 | 节点 | Y | MC 点数 | 方法 | 初态比例 | 状态 | forward s | backward s | peak MiB | 轨迹最大差 | 最大 FD 相对误差 | 方向数 | 最终后端复检 |
|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---|
'''
for r in rows:
    text+=f"| [{r['file']}](results/{r['file']}) | {r['nodes']} | {r['Y']:g} | {r['samples']} | {r['method']} | {r['amplitude_scale']:g} | {r['status']} | {fmt(r['forward_s'])} | {fmt(r['backward_s'])} | {fmt(r['peak_MiB'])} | {fmt(r['trajectory_max_abs'])} | {fmt(r['max_FD_relative_error'])} | {r['directions']} | {'通过' if r['final_backend_verified'] else '未完成'} |\n"
text+='''
失败记录会保留在表中。初态比例为 1 的 MV 尾部存在精确 N=1，因此 r≈100 的
中心扰动 N(1-N) 为零，不能用来验收该处独立自由度；这些试验不代替比例 0.8 的
完整网格验收。固定 h=0.1、571 节点、比例 0.8 的试验出现后期扰动放大和 UV cut
分支切换，详见 `results/benchmark_571_y2_mc2048.cut_diagnostics.json`。
'''
(ROOT/'VALIDATION.md').write_text(text)

# Document exactly which files differ from the protected vendor source.
vendor=ROOT/'torch_nlo_clean/src/nlo_torch'
current=ROOT/'src/nlo_torch'
added=[]
changed=[]
for path in sorted(current.rglob('*')):
    if not path.is_file() or '__pycache__' in path.parts:
        continue
    relative=path.relative_to(current)
    old=vendor/relative
    if not old.exists():
        added.append('src/nlo_torch/'+str(relative))
    elif path.read_bytes()!=old.read_bytes():
        changed.append('src/nlo_torch/'+str(relative))
changes='''# 修改文件清单

`torch_nlo_clean/` 是受保护的生产版本，未修改。`src/nlo_torch/` 是独立副本；
下列是相对于生产副本的新增和实际修改，其余复制文件内容一致。

## 实际修改

'''+''.join(f'- `{p}`\n' for p in changed)+'\n## 新增实现\n\n'+''.join(f'- `{p}`\n' for p in added)
changes+='\n## 工程、测试及结果\n\n'
changes+=''.join(f'- `{p.relative_to(ROOT)}`\n' for folder in ('scripts','tests') for p in sorted((ROOT/folder).glob('*.py')))
changes+='- `pyproject.toml`、`.gitignore`、`README.md`、`VALIDATION.md`、`NUMERICAL_FINDINGS.md`、`REPORT.md`\n- `results/`：原生产版本 SHA256、构建和测试日志、benchmark JSON/CSV、采样重放及轨迹、诊断图、安装 wheel。\n'
(ROOT/'CHANGES.md').write_text(changes)
print(json.dumps(dict(cases=len(rows),statuses={s:sum(r['status']==s for r in rows) for s in sorted({r['status'] for r in rows})}),ensure_ascii=False))
