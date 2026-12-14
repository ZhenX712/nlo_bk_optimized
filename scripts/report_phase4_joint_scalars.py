"""Summarize actual joint continuation artifacts; no BK/DIS evaluations."""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from phase4_joint_scalars import OUTPUT, SOURCE


def load(path):
    return json.loads(path.read_text())


def plot(
    root, before, after, k, budget, after_label="joint final", before_label="iteration16 / b14a280"
):
    y = (0, 2, 4, 6, 8, 10)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    for i, (ax, value) in enumerate(zip(axes.flat, y, strict=True)):
        ax.plot(k, before[i], "--", label=before_label)
        if after is not None:
            ax.plot(k, after[i], label=after_label)
        ax.set_xscale("log")
        low = before[i].min() if after is None else min(before[i].min(), after[i].min())
        high = before[i].max() if after is None else max(before[i].max(), after[i].max())
        if low < 0:
            ax.set_yscale("symlog", linthresh=1e-12)
            ax.set_ylim(2 * low, 1.2 * high)
        else:
            ax.set_yscale("log")
        ax.set(title=f"Y={value}, MC={budget}", xlabel="k [GeV]", ylabel="S(k,Y)")
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    fig.savefig(root / f"full_spectra_{budget}.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, window in zip(axes, ((2, 5), (5, 11)), strict=True):
        mask = (k >= window[0]) & (k <= window[1])
        for i, color in ((0, "#111827"), (1, "#2563eb"), (2, "#dc2626")):
            ax.plot(k[mask], before[i, mask], "--", color=color, label=f"Y={y[i]} before")
            if after is not None:
                ax.plot(k[mask], after[i, mask], color=color, label=f"Y={y[i]} after")
        ax.set(yscale="log", xlim=window, xlabel="k [GeV]", ylabel="S(k,Y)")
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8, ncol=2)
    fig.savefig(root / f"Y0_Y2_Y4_zoom_{budget}.png", dpi=170)
    plt.close(fig)


def blocked_report(root, status):
    """A failed prerequisite is an experiment result, never a trained candidate."""
    check = load(root / "validation/gradient_validation.json")
    retry = load(root / "validation/coupling_epsilon_convergence.json")
    uv = load(root / "validation/frozen_coupling_uv/result.json")
    branches = load(root / "validation/branch_summary.json")
    m = load(root / "validation/stage_cache/objectives.json")
    s = np.load(root / "validation/stage_cache/full_spectra.npz")
    plot(root, s["spectrum"], None, s["k"], 100000)
    wall = (root / "status.json").stat().st_mtime - (root / "input_provenance.json").stat().st_mtime
    lines = [
        "# Phase4 联合标量精调：被最小梯度验证阻塞",
        "",
        "**没有启动联合参数更新：0 次 optimizer.step，0 次动态候选，0 次接受。**",
        "",
        "当前正式接续点仍为 b14a280 的 phase4_y0_ordering/final.pt、iteration16。"
        "源 checkpoint 未覆盖。代码已打通可训练 log(C2) 并实现联合约束搜索，"
        "但本次真实预算的 C2 方向检查没有通过，不能报告谱形改善。",
        "",
        "|量|原始/当前（未更新）|",
        "|---|---:|",
        "|网络自由参数|15914|",
        "|C2|0.6793682990014769|",
        "|sigma0|80.0000004|",
        "|原训练 Loss|2.2614702887377316|",
        "|原训练 Loss 硬上限|2.2999|",
        "|初态原硬约束|通过|",
        f"|五快度正性+严格递减 Loss|{m['primary']['total']:.15g}|",
        f"|含三组排序的联合谱 Loss|{m['joint_spectral_loss']:.15g}|",
        "",
        "## 已验证的链路",
        "",
        "- 上层公开接口直接透传 FP64 log_c2 Tensor；旧固定 C2 接口保留。",
        "- fresh adaptive 使用当前实际 C2 建立新 state / importance 资源；"
        "实际评估 C2、采样适应 C2、nominal config 与 replay 使用情况独立记录。",
        "- 网络谱梯度范数 7038.837188975917；dL谱/dlog(C2)=-231.8287543834635。",
        "- dL原始/dlog(C2)=-0.006977748326714748；"
        "dL原始/dlog(sigma0)=3.5075025423517183；均为有限 FP64。",
        "- sigma0 与 BK Loss 无直接连接。原训练 Loss 仍来自原冻结 DIS 路径，"
        "不是重算的真实 HERA chi2。",
        f"- 同一 replay 的 forward 最大差 {check['checkpoint_forward_max_abs']:.7g}；"
        f"完整参数谱梯度相对差 {check['full_gradient_relative']:.7g}；"
        f"最大绝对差 {check['full_gradient_max_abs']:.7g}；"
        f"log(C2) 梯度相对差 {check['log_c2_gradient_relative']:.7g}。",
        "",
        "## 未通过的代表性 C2 方向检查",
        "",
        "保持同一采样、importance grid、接受步长及基准实际 Loss cotangent。"
        "容差始终为 2e-6 + 5e-4*abs(解析值)，没有放宽。",
        "",
        "|分支设置|h|中心差分|绝对误差|相对误差|结果|",
        "|---|---:|---:|---:|---:|---|",
        f"|动态 UV，固定 replay|1e-5|{check['fixed_replay_log_c2_fd']:.12g}|"
        f"{check['fd_abs_error']:.8g}|"
        f"{check['fd_abs_error'] / abs(check['analytic_log_c2']):.6%}|失败|",
    ]
    for item in retry["checks"]:
        lines.append(
            f"|动态 UV，固定 replay|{item['epsilon']:g}|"
            f"{item['finite_difference']:.12g}|{item['absolute_error']:.8g}|"
            f"{item['relative_error']:.6%}|失败|"
        )
    lines += [
        f"|冻结 UV，其余原分支动态|{uv['epsilon']:g}|"
        f"{uv['finite_difference']:.12g}|{uv['absolute_error']:.8g}|"
        f"{uv['relative_error']:.6%}|失败|",
        "",
        "仅冻结 UV 时，基准 trajectory、spectrum 与原 replay **逐位相同**。"
        "冻结 UV 后仍有偏差，因此不能将全部误差归于 UV cut。",
        "",
        "## 具体分支证据与尚未分离的残差",
        "",
        "完全冻结已有插值分支的 +h 重放完成；-h 重放失败：基准 S=1-N>0 "
        "的节点进入 S<=0，使固定的正对数分支超出定义域。没有以裁剪、"
        "nan_to_num 或更改核的方式掩盖。",
        "",
        f"仅冻结 UV 的 -h 记录 {branches['-1']['changed_stage_count']} 个 RK stage "
        f"发生 {branches['-1']['total_branch_event_count']} 次输入分支标志变化；"
        "+h 没有此类标志变化。首次见 step34/first。",
        "",
        "实际输出中的首个相同类型跨界位于 Y≈6.8，r=775.3069627190339，"
        "baseline N=0.9999999999999628、S=3.7192471324942744e-14，"
        "-h trial N=1、S=0。另见 Y≈7.2、7.4。详见 validation/branch_summary.json。",
        "",
        "**尚未定量分离其余分支切换、FP64 相消与解析 backward 残差。**"
        "当前证据不能认定 CUDA VJP 错误，也不能认定偏差全部来自分支。"
        "遵守本轮不重开发 solver、不扩大历史验收的范围，停止训练。",
        "",
        "## 标量条件数与初始化",
        "",
        "原 dlog(C2)/draw≈0.553225845，未明显饱和；"
        "dlog(sigma0)/draw≈5e-9，接近下界且强烈饱和。"
        "物理 log 坐标绕开 raw sigmoid 饱和，保持原物理区间，"
        "不放宽边界。sigma0 仍受 80 下界限制。",
        "",
        "廉价全区间 sigma0 检查的最优位置在下界内侧，原 Loss 仅改善 "
        "1.75375101e-8。检查后已恢复原值；没有把这一诊断作为训练更新。",
        "",
        "joint_initialization_unoptimized.pt 保存原始 legacy 网络、精确 joint_state、"
        "原始 optimizer_state 和转换坐标后的 optimizer_state；明确标记 unoptimized。"
        "不是接受候选，不存在本轮 final.pt。",
        "",
        "## 五个目标快度与排序基准",
        "",
        "以下全部为未改变的 iteration16、100000/seed7 实际结果。",
        "",
        "|Y|负谱|floor违规|回升|严格递减违规|平段|最小谱|",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    p = m["primary"]
    for i, y in enumerate((2, 4, 6, 8, 10)):
        names = (
            "negative_count",
            "floor_violations",
            "rising_intervals",
            "strict_violations",
            "flat_intervals",
        )
        lines.append(
            f"|{y}|" + "|".join(str(p[key][i]) for key in names) + f"|{p['minimum'][i]:.12g}|"
        )
    lines += ["", "|实验性排序|Loss|违规点|最大归一化违规|", "|---|---:|---:|---:|"]
    for pair, item in m["ordering"].items():
        lines.append(
            f"|{pair}|{item['loss']:.12g}|{item['violations']}|{item['maximum_violation']:.12g}|"
        )
    lines += [
        "",
        "排序仅在 k=[2,11]、margin=0，max+Top32+全窗口平方项；没有启动 1% 分支。",
        "",
        "## 实际耗时与限制",
        "",
        f"缓存 fresh forward {check['stage_cache_timing']['bk_forward_s']:.3f}s，"
        f"缓存 combined backward {check['stage_cache_timing']['combined_backward_s']:.3f}s；"
        f"checkpoint backward {check['checkpoint_timing']['combined_backward_s']:.3f}s。"
        "训练缓存路径反向 RHS 重算次数为 0；两种模式各执行 200 次 K1 和 200 次 K2/Kf VJP。",
        "",
        f"缓存峰值分配显存 {check['stage_cache_timing']['peak_allocated_bytes'] / 2**30:.3f} GiB。"
        f"含验证失败与定位的总墙钟约 {wall / 60:.2f} 分钟；并非优化迭代耗时。",
        "",
        "没有最终接受候选，因此未新增 500000 点演化；没有 HERA 重拟合、"
        "径向分析、核分解、中间快度优化或历史全量梯度验收。"
        "生产物理核、UV cut、积分定义、正式阈值和 acceptance_gate 均未改动。",
        "",
        "## 运行记录",
        "",
        "```bash",
        "python -u scripts/phase4_joint_scalars.py --updates 5",
        "python -u scripts/phase4_joint_scalars.py --continue-validation --updates 5",
        "python -u scripts/phase4_coupling_branch_check.py --output <experiment>",
        "python -u scripts/phase4_coupling_branch_check.py --output <experiment> --uv-only",
        "```",
        "",
        "全部命令使用 FP64 CUDA 环境、PYTHONPATH=src:.testdeps:scripts，"
        "MC=100000、seed7、Ymax10；mask 诊断仅验证同一 C2 方向。",
        "",
    ]
    (root / "RUN_REPORT.md").write_text("\n".join(lines))


def run(root):
    status = load(root / "status.json")
    if status["status"] != "complete_experimental":
        blocked_report(root, status)
        export(root)
        return
    history = load(root / "history.json")
    trials = load(root / "trials.json")
    baseline = load(root / "validation/stage_cache/objectives.json")
    final_low = history[-1]["after"]
    high = load(root / "final_500000/objectives.json")
    high_before = load(SOURCE / "final_500000/objectives.json")
    before_s = np.load(root / "validation/stage_cache/full_spectra.npz")
    final_s = np.load(Path(history[-1]["path"]) / "full_spectra.npz")
    high_s = np.load(root / "final_500000/full_spectra.npz")
    high_before_s = np.load(SOURCE / "final_500000/full_spectra.npz")
    k = before_s["k"]
    assert np.array_equal(k, high_before_s["k"])
    plot(root, before_s["spectrum"], final_s["spectrum"], k, 100000)
    plot(root, high_before_s["spectrum"], high_s["spectrum"], k, 500000)
    columns = (
        "update",
        "C2",
        "sigma0",
        "original_loss",
        "joint_spectral_loss",
        "primary_loss",
        "cross_0_2",
        "cross_2_4",
        "cross_0_4",
        "Y10_negative",
        "Y10_rising",
        "elapsed_s",
        "rho",
    )
    with (root / "progress.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerow(
            dict(
                update=0,
                C2=0.6793682990014769,
                sigma0=80.0000004,
                original_loss=2.2614702887377316,
                joint_spectral_loss=baseline["joint_spectral_loss"],
                primary_loss=baseline["primary"]["total"],
                cross_0_2=baseline["ordering"]["0_2"]["loss"],
                cross_2_4=baseline["ordering"]["2_4"]["loss"],
                cross_0_4=baseline["ordering"]["0_4"]["loss"],
                Y10_negative=baseline["primary"]["negative_count"][-1],
                Y10_rising=baseline["primary"]["rising_intervals"][-1],
            )
        )
        for rec in history:
            m = rec["after"]
            writer.writerow(
                dict(
                    update=rec["update"],
                    C2=rec["C2"],
                    sigma0=rec["sigma0"],
                    original_loss=rec["original_after"],
                    joint_spectral_loss=m["joint_spectral_loss"],
                    primary_loss=m["primary"]["total"],
                    cross_0_2=m["ordering"]["0_2"]["loss"],
                    cross_2_4=m["ordering"]["2_4"]["loss"],
                    cross_0_4=m["ordering"]["0_4"]["loss"],
                    Y10_negative=m["primary"]["negative_count"][-1],
                    Y10_rising=m["primary"]["rising_intervals"][-1],
                    elapsed_s=rec["elapsed_s"],
                    rho=rec["rho"],
                )
            )
    lines = [
        "# Phase4 联合标量精调实际结果",
        "",
        "从 b14a280、iteration16 完整网络及 SGD 状态接续；实验性，历史 acceptance_gate 未改变。",
        "",
        f"有效更新 {len(history)}；全部候选 {len(trials)}；动态 BK 候选 "
        f"{status['dynamic_candidates']}；动态接受率 "
        f"{len(history) / status['dynamic_candidates']:.1%}。",
        "",
        "|量|优化前|最终|",
        "|---|---:|---:|",
        f"|C2|0.6793682990014769|{status['final_scalars']['C2']:.17g}|",
        f"|sigma0|80.0000004|{status['final_scalars']['sigma0']:.17g}|",
        f"|原训练 Loss|2.2614702887377316|{status['final_original_loss']:.16g}|",
        f"|100k 联合谱 Loss|{baseline['joint_spectral_loss']:.10g}|"
        f"{final_low['joint_spectral_loss']:.10g}|",
        f"|500k 联合谱 Loss|{high_before['joint_spectral_loss']:.10g}|"
        f"{high['joint_spectral_loss']:.10g}|",
        "",
        "原训练 Loss 来自原冻结 DIS 路径；不是重新计算的真实 HERA chi2。",
        "",
        "## 五个目标快度",
        "",
        "|MC|Y|负谱 before→after|回升 before→after|严格递减违规 before→after|平段 before→after|",
        "|---|---:|---|---|---|---|",
    ]
    for mc, b, a in ((100000, baseline, final_low), (500000, high_before, high)):
        for i, y in enumerate((2, 4, 6, 8, 10)):
            values = [
                f"{b['primary'][name][i]}→{a['primary'][name][i]}"
                for name in (
                    "negative_count",
                    "rising_intervals",
                    "strict_violations",
                    "flat_intervals",
                )
            ]
            lines.append(f"|{mc}|{y}|" + "|".join(values) + "|")
    lines += [
        "",
        "## 实验性排序约束",
        "",
        "margin=0，k=[2,11]，max+Top32+全窗口平方项。",
        "",
        "|MC|排序|Loss before→after|违规点 before→after|最大违规 before→after|",
        "|---|---|---|---|---|",
    ]
    for mc, b, a in ((100000, baseline, final_low), (500000, high_before, high)):
        for pair in ("0_2", "2_4", "0_4", "0_6", "0_8", "0_10"):
            u, v = b["ordering"][pair], a["ordering"][pair]
            lines.append(
                f"|{mc}|{pair}|{u['loss']:.7g}→{v['loss']:.7g}|"
                f"{u['violations']}→{v['violations']}|"
                f"{u['maximum_violation']:.7g}→{v['maximum_violation']:.7g}|"
            )
    lines += [
        "",
        "## 梯度与数值限制",
        "",
        "首次固定 replay 的 h=1e-5 方向检查失败，保留在 validation/gradient_validation.json。",
        "更小步长的完整结果在 validation/coupling_epsilon_convergence.json；"
        "不能据此宣称历史生产动态梯度验收通过。",
        "",
        "C2 sampling/step binding 逐候选记录；sigma0 与 BK 不连接。"
        "原 sigma sigmoid 的 dlog(sigma0)/draw≈5e-9；物理 log 坐标消除这一饱和，"
        "但原物理下界限制其实际下降余量。",
        "",
        "最终复核只执行一次 500000/seed7；未执行 HERA 重拟合、多 seed、"
        "历史全量梯度验收或额外中间快度优化。",
        "",
        f"原训练 Loss 上限 2.2999；最终初态原硬约束通过：{status['final_initial_passed']}。",
        "",
        "## 运行与恢复",
        "",
        "```bash",
        "PYTHONPATH=src:.testdeps:scripts python -u scripts/phase4_joint_scalars.py --updates 5",
        "# 首次 epsilon 检查失败后，保留原记录并只重试同一方向：",
        "PYTHONPATH=src:.testdeps:scripts python -u scripts/phase4_joint_scalars.py "
        "--continue-validation --coupling-epsilons 3e-6 1e-6 --updates 5",
        "```",
        "",
        "final.pt 保存 legacy model_state、精确 joint_state、优化器、D 坐标尺度、"
        "C2、sigma0、N0、原约束与最终高预算指标。精确续训应加载 joint_state "
        "及 optimizer_state，勿再次转换已转换的动量坐标。",
        "",
    ]
    (root / "RUN_REPORT.md").write_text("\n".join(lines))
    export(root)


def export(root):
    target = Path(__file__).resolve().parents[1] / "results/phase4_joint_scalars"
    target.mkdir(parents=True, exist_ok=True)
    for file in root.rglob("*"):
        if file.is_file() and file.suffix in {
            ".json",
            ".npz",
            ".log",
            ".csv",
            ".png",
            ".md",
            ".txt",
        }:
            dest = target / file.relative_to(root)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, dest)
    manifest = {}
    for file in sorted(root.rglob("*")):
        if file.is_file() and file.name != "artifact_manifest.json":
            manifest[str(file.relative_to(root))] = dict(
                bytes=file.stat().st_size,
                sha256=hashlib.file_digest(file.open("rb"), "sha256").hexdigest(),
            )
    for directory in (root, target):
        (directory / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(target / "RUN_REPORT.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
