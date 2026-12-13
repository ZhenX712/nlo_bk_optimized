"""Render reports from measurements, keeping pending and failed items explicit."""
# ruff: noqa: E501

from physical_amplitude import ROOT, read
from refiner_archive import Q


def maybe(p):
    return read(p) if p.exists() else None


def publish(name, body):
    (ROOT / name).write_text(body)
    (Q / name).write_text(
        body.replace("](results/spectral_refiner/", "](")
        .replace("](src/", "](../../src/")
        .replace("](scripts/", "](../../scripts/")
        .replace("](tests/", "](../../tests/")
    )


def render():
    overview = maybe(Q / "analysis/status.json") or {}
    cases = {}
    for label, root in [
        ("positivity", Q / "positivity"),
        ("positivity continuation", Q / "positivity_recovery"),
        ("strict", Q / "strict"),
        ("smoothness", Q / "smooth_refinement"),
    ]:
        result = maybe(root / "result.json")
        entries = [read(f) for f in sorted(root.glob("branches/main/accepted/*.json"))]
        cases[label] = (result, entries, root)
    text = "# Differentiable BK Spectral Refiner（experimental）\n\n"
    text += "公共接口位于 [spectral_refiner](src/nlo_torch/spectral_refiner)。输入为完整 FP64 N0 Tensor 或 CSV、NPZ、可信本地检查点，显式提供 r、k、固定 C² 对应的 BKConfig 和原正式物理配置。evaluate 保留输入计算图，直接执行真实 BK 与原 Filon。refine 冻结初态生产者，以完整自由网格执行已有物理振幅 B、QP、信赖域与向内保护。参数化保持精确饱和与最小半径边界。\n\n"
    text += "优化后输出 N0、NrY、谱、初态审计、全部配置逐切片审计、梯度、径向贡献以及接受和失败记录。独立四配置 MC=100000/500000、seed=7/59 与独立 Gauss24/40 为最终接受的必要条件。原正式 floor、margin、gamma 和 gamma 非增定义保持原样。没有对 Y>0 加 gamma 约束。\n\n"
    text += (
        "第 41 步完整封存于 [regression41](results/spectral_refiner/regression41/manifest.json)。"
    )
    regression = maybe(Q / "regression_interface/verified.json")
    if regression:
        text += f"公共接口重新计算的初态、轨迹和谱逐位相同，完整 VJP 相对差 {regression['gradient_relative_error']:.4g}，Loss 为 {regression['loss']:.12g}。\n\n"
    text += "|分支|完成状态|接受数|目标值变化|负谱点变化|\n|---|---|---:|---|---|\n"
    for label, (result, entries, root) in cases.items():
        loss = (
            f"{entries[0]['loss'][0]:.9g} → {entries[-1]['loss'][1]:.9g}" if entries else "尚无接受"
        )
        counts = (
            f"{entries[0]['counts'][0]} → {entries[-1]['counts'][1]}" if entries else "尚无接受"
        )
        text += f"|{label}|{result['status'] if result else '运行中 / 未完成'}|{len(entries)}|{loss}|{counts}|\n"
    text += "\n严格递减分支重新计算 Ymax=3.4 的轨迹与伴随。使用 Y=1.2、1.4、3.2、3.4 的独立 focused 目标与代表性签名残差 VJP，额外保护全输出正性、已通过的低快度谱形和全部初态正式条件。已恢复区域逐点检查，不能用全网格平均抵消恶化。\n\n"
    text += "选择恢复目标前，对独立配置和积分方法执行 restore、protect、uncertain 分类。严格递减只使用基准中一致违规的支持，其他已通过区间由非线性验收保护。平滑性必须有独立离散与积分证据。零 Loss 或零有效梯度不计为下降成功。\n\n"
    text += "新优化接口仍是实验适配层，需要源代码工作区及原 Filon/正式审计资源。当前优化与局部多精度验收在原571/8002网格上核验，不能据此声称任意网格上的优化已通过验收。evaluate 可使用与输入网格一致的独立 Filon plan。精确 N=0 可进入 BK evaluate，但当前正式 log-N gamma 样条在该处无定义，refine 会明确失败，不替换为 epsilon。多精度局部接口保留原 log-N 上截断，对截断根分段；80/128/256 bit 的积分与符号单独检查，不能把根位置末位不稳定当作已收敛。原严格梯度 gate 仍需独立判断。\n\n"
    text += "positivity continuation 从本轮最近接受状态继续，没有重新从41步开始。前两次接受记录中的 seconds 仅含当时记录的后更新梯度开销；完整 forward、QP、独立积分和墙钟事件保存在各自 record.json、proposal.json 与 events.jsonl，不能将该字段误作全部实验成本。\n\n"
    text += "物理振幅 B 保留原0.001度量阻尼，正式约束不变。Tensor evaluate 保留生产网络计算图；refine 冻结生产者，QP、候选选择、采样适应与接受步长选择不参与求导。完整自由度由每个输入的固定节点确定，第41步为566维，所选网络因精确饱和节点不同而具有506、526、524维。\n\n"
    text += "```python\nfrom pathlib import Path\nfrom nlo_torch.spectral_refiner import RefinerConfig, SpectralRefiner\n\ncfg = RefinerConfig(output=Path('results/my_refinement'),\n                    physics=formal_physics, bk=bk_config,\n                    maxy=3.4, objective='auto')\napi = SpectralRefiner(r, k, cfg, plan=formal_filon_plan)\nflow, spectrum = api.evaluate(N0)  # 完整FP64 Tensor计算图\nresult = api.refine(N0)           # 冻结生产者的独立约束修正\n```\n\n"
    text += "长快度终态按实际完成情况列出。原正式窗口与全输出验收分别判断。\n\n|分支|seed|正式窗口|全快度正性|全快度严格递减|负谱点|严格违规|\n|---|---:|---|---|---|---:|---:|\n"
    for label, (_, _, root) in cases.items():
        for seed in (7, 59):
            long = maybe(root / f"long/final_seed{seed}.json")
            if long:
                a = long["methods"]["Gauss40"]
                text += f"|{label}|{seed}|{a['formal_pass']}|{a['all_positive']}|{a['all_strict']}|{a['negative']}|{a['strict']}|\n"
    text += "\n"
    text += "[全部提议](results/spectral_refiner/analysis/trials.csv) · [逐谱指标](results/spectral_refiner/analysis/spectra.csv) · [运行命令](results/spectral_refiner/REPRODUCE.md) · [梯度验收](GRADIENT_ACCEPTANCE_STATUS.md)\n"
    publish("SPECTRAL_REFINER.md", text)
    smooth = maybe(Q / "smoothness/validation.json")
    text = "# 局部谱平滑性目标验证（experimental）\n\n"
    text += "正性 residual 为 (floor−S)/scale，严格递减 residual 为 ΔS/(Δln k·slope_scale)+margin，完全沿用原定义。每片使用最大正部平方与 Top-32 正部平方均值，联合目标保留各片和及最坏片。平段会产生严格 margin 违规，正但回升的谱优先恢复严格递减。\n\n"
    text += "平滑诊断只在连续五个谱值都为正时取 log。先求有效斜率 −Δln S/Δln k，再对其取三阶非均匀 log-k 差商并以局部宽度三次方无量纲化。二次有效斜率的正常变化被保留。至少三个相邻交替变化才进入高频异常候选，不指定固定幂律或零物理曲率。\n\n"
    text += "证据来自四预算/seed配置、Gauss24/40、571与1141径向节点，以及0.2与0.1快度输出步长的真实 forward。信号须超过观测误差四倍，另传播 FP64 对数、Bessel 参数与求和相消误差。证据门槛只控制目标支持，正式物理阈值不变。非正谱不取 log，高动量数值未解析区域不产生平滑训练梯度。\n\n"
    if smooth:
        text += f"实际检查得到 {smooth['points']} 个满足基本收敛证据的点，其中 {smooth['alternating_points']} 个符合重复交替标准。详细位置和误差见 [证据](results/spectral_refiner/smoothness/evidence.npz)。\n\n"
    else:
        text += "离散收敛计算尚未完成，不能据此声称识别或消除了真实异常振荡。\n\n"
    text += "公共目标的正性、严格递减与平滑性 VJP、非正谱处理以及神经网络参数回传均有独立回归测试。合成函数测试只验证定义和导数，不替代实际初态的物理验收。\n"
    publish("SMOOTHNESS_OBJECTIVE_VALIDATION.md", text)
    screen = maybe(Q / "network/screen_all.json")
    text = "# 真实网络初态迁移（experimental）\n\n用户要求修正后真实总 HERA χ² 不允许增加。各网络保持原固定 C²、σ₀ 和全部权重，优化对象为完整径向初态。网络输入取自原真实输出归档并核对 checkpoint 和 export SHA256。以前训练导出的 χ² 与本轮真实 BK+DIS 的 χ² 分别保存。\n\n"
    if screen:
        text += f"筛查 {screen['count']} 个不同 checkpoint，{screen['initial_pass']} 个通过当前初态及连续 gamma 审计，优先选取三个通过者。初轮未入选及数值失败结果保留在 network_selection_v1。\n\n"
    text += "|候选|固定 C²|网络与 checkpoint|实际状态|接受数|\n|---|---:|---|---|---:|\n"
    for p in sorted((Q / "network").glob("network_*"), key=lambda p: int(p.name.split("_")[-1])):
        i = int(p.name.split("_")[-1])
        src = maybe(p / "source.json") or {}
        result = maybe(p / "transfer.json")
        fail = maybe(p / "failed.json")
        label = (
            result["status"] if result else "失败 " + fail["error"] if fail else "运行中 / 未完成"
        )
        text += f"|{i}|{src.get('C2', '')}|{src.get('checkpoint', '')}|{label}|{result.get('accepted', 0) if result else 0}|\n"
    text += "\nDirectHERA 复用冻结的生产 DIS、相关 HERA 协方差与407点选择，真实 FP64 BK 演化至Y=10，固定C²与σ₀、不更新网络。相关系统误差仍按原χ²定义解析消元。独立HERA审计保留原生产DIS精度分派，包括float32表与cuda_accurate内部计算；它不属于本轮全FP64 BK/Filon梯度链的验收。每个候选需通过 χ²_after≤χ²_before 才接受。积分未收敛计数单列，点估计下降不等价于已取得独立积分收敛证书。未完成实际 χ² 的候选不宣称保留拟合质量。\n\n"
    text += "首批三个输出来自真实 checkpoint，其中两个属于同一训练轨迹的不同阶段，不能视作三个独立网络族。其余初态审计通过者另做真实BK目标筛查。没有可靠恢复目标时保留原初态，零Loss不作为有效更新。\n\n"
    for p in sorted((Q / "network").glob("network_*"), key=lambda p: int(p.name.split("_")[-1])):
        baseline = maybe(p / "HERA_baseline.json")
        if baseline:
            text += f"{p.name} 真实基准总χ²={baseline['total_chi2']:.12g}，允许增加0。\n\n"
    text += "[来源与全部筛查](results/spectral_refiner/network/screen_all.json) · [真实迁移结果](results/spectral_refiner/network)\n"
    publish("NETWORK_INITIAL_STATE_TRANSFER.md", text)
    text = "# 严格梯度验收状态\n\n历史 gate 的容差保持 atol=2×10⁻⁶、rtol=5×10⁻⁴。在新的独立目录重跑，原始结果不覆盖。完整方向为三个随机方向和小r、过渡区、大r各一个局部方向，中心差分 eps=2×10⁻⁵。旧0.8倍MV初态仅作为历史测试输入，不用于修正器或网络迁移的物理起点。\n\n"
    text += "|MC|Y|状态|已完成方向|失败方向|\n|---:|---:|---|---:|---|\n"
    for key, g in overview.get("gates", {}).items():
        mc, y = key.split("_")
        text += f"|{mc}|{y}|{g['status']}|{g['directions']}|{', '.join(d['name'] for d in g['failures'])}|\n"
    text += "\n上述 gate 固定 Sobol/importance 和RK接受步长，但保留动态UV与其他核分支。历史目标对轨迹线性，不涉及Top-K或正部Loss集合切换。冻结诊断逐stage记录原cut_diagnostics，分别冻结UV和其他分支，并报告解析VJP残差。Y=10会选择实际最差方向，不沿用已经通过的方向。\n\n"
    for f in sorted((Q / "gradient_acceptance/frozen").glob("*/decomposition.json")):
        a = read(f)
        text += (
            f"冻结诊断 {f.parent.name}，方向 {a.get('direction', '未记录')}，状态 {a['status']}。"
        )
        for e in a["eps"]:
            text += f" eps={e['eps']:.2g}，UV项 {e['UV_branch_effect']:.6g}，其他分支项 {e['other_branch_effect']:.6g}，固定分支残差 {e['frozen_branch_FD_minus_VJP']:.6g}。"
        text += "\n\n"
    text += "fresh动态方向检查另外重新适应importance和RK步长，不将这些决策视作可微。实际fresh下降、固定分支一致和严格历史gate分别报告。未完成的方向不能计通过，修正器下降和小规模网络回传测试均不替代此验收。\n\n"
    text += "[原始新 gate](results/spectral_refiner/gradient_acceptance) · [逐方向失败](results/spectral_refiner/analysis/gradient_gates.json)\n"
    publish("GRADIENT_ACCEPTANCE_STATUS.md", text)


if __name__ == "__main__":
    render()
