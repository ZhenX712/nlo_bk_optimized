"""Artifact-only comparison of C2 and NN improvements and computation costs."""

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
from phase4_c2_priority import OUTPUT
from report_phase4_joint_scalars import plot


def load(path):
    return json.loads(path.read_text())


def run(root):
    status = load(root / "status.json")
    assert status["status"] == "complete_experimental"
    meta = load(root / "input_provenance.json")
    blocks = load(root / "blocks.json")
    initial = load(root / "initial_objectives.json")
    low = status["final_low_objectives"]
    high = status["final_high_budget"]
    before = np.load(root / "initial_full_spectra.npz")
    after = np.load(Path(status["final_low_archive"]) / "full_spectra.npz")
    iteration = status["final_iteration"]
    plot(
        root,
        before["spectrum"],
        after["spectrum"],
        before["k"],
        100000,
        before_label="iteration19 / 3410c56",
        after_label=f"C2-priority / iteration{iteration}",
    )
    if high["executed"]:
        b = np.load(Path(meta["source_high_archive"]) / "full_spectra.npz")
        a = np.load(root / "final_500000/full_spectra.npz")
        plot(
            root,
            b["spectrum"],
            a["spectrum"],
            b["k"],
            500000,
            before_label="iteration19 / 3410c56",
            after_label=f"C2-priority / iteration{iteration}",
        )
    gain_c = sum(r["C2_loss_decrease"] for r in blocks)
    gain_n = sum(r["network_loss_decrease"] for r in blocks)
    time_c = sum(r["C2_search_s"] for r in blocks)
    time_n = sum(r["network_s"] for r in blocks)
    total_gain = initial["joint_spectral_loss"] - low["joint_spectral_loss"]
    assert abs(total_gain - gain_c - gain_n) < 1e-10
    summary = dict(
        initial_iteration=19,
        final_iteration=iteration,
        effective_network_updates=status["effective_network_updates"],
        C2_candidate_forwards=status["total_C2_candidate_forwards"],
        C2_loss_decrease=gain_c,
        network_loss_decrease=gain_n,
        total_loss_decrease=total_gain,
        C2_fraction=gain_c / total_gain if total_gain > 0 else None,
        C2_search_s=time_c,
        network_s=time_n,
        C2_decrease_per_s=gain_c / time_c,
        network_decrease_per_s=gain_n / time_n,
        C2_gradient_updates=0,
        C2_diagnostics=0,
        final_500000_count=int(high["executed"]),
        final_high_budget_pass=high.get("passed"),
        initial_guards_pass=status["initial_hard_conditions"]["passed"],
        original_loss_cap_pass=status["original_loss"] <= 2.2999,
        total_s=status["total_s"],
        loss_telescope_error=total_gain - gain_c - gain_n,
        acceptance_gate="unpassed_unchanged",
    )
    candidates = []
    trials = []
    for block in blocks:
        path = root / f"block_{block['block']:02d}"
        candidates += [dict(block=block["block"], **r) for r in load(path / "C2_search.json")]
        trials += [
            dict(block=block["block"], path=str(f), **load(f))
            for f in sorted((path / "network").glob("update_*/try_*/decision.json"))
        ]
    summary.update(
        network_total_candidates=len(trials),
        network_dynamic_candidates=sum(
            r["status"] in ("accepted_experimental", "rejected_dynamic") for r in trials
        ),
        network_cheap_rejections=sum(
            r["status"] in ("rejected_initial", "rejected_prediction") for r in trials
        ),
        network_update_goal_met=3 <= status["effective_network_updates"] <= 5,
    )
    failed_families = {}
    for trial in trials:
        for family, value in trial.get("initial", {}).get("residual_max", {}).items():
            if value > 0:
                failed_families[family] = failed_families.get(family, 0) + 1
    summary["failed_initial_families"] = failed_families
    old_initial = load(root / "initial_audit.json")
    lines = [
        "# Experimental Phase4 C2-priority continuation",
        "",
        "从 3410c56、phase4_alternating_scalars/final.pt（iteration19）完整接续。"
        "网络、optimizer、C2、sigma0 和源步长均恢复，未重新初始化。",
        "",
        f"已执行 {len(blocks)} 个有界 C2 搜索块，真实候选 forward 总数 "
        f"{status['total_C2_candidate_forwards']}（每块≤3）；有效网络更新 "
        f"{status['effective_network_updates']}，最终 iteration{iteration}。",
        "",
        "|量|iteration19|最终|",
        "|---|---:|---:|",
        f"|C2|{meta['initial_scalars']['C2']:.17g}|{status['final_scalars']['C2']:.17g}|",
        f"|sigma0|{meta['initial_scalars']['sigma0']:.17g}|{status['final_scalars']['sigma0']:.17g}|",
        f"|原训练 Loss|{old_initial['original_loss']:.15g}|{status['original_loss']:.15g}|",
        f"|100k 联合谱 Loss|{initial['joint_spectral_loss']:.12g}|"
        f"{low['joint_spectral_loss']:.12g}|",
        f"|100k 正性+严格递减 Loss|{initial['primary']['total']:.12g}|"
        f"{low['primary']['total']:.12g}|",
        "",
        "原训练 Loss 为原冻结 DIS 路径上的既有目标；不是重算的真实 HERA chi2。"
        "上限仍为2.2999，sigma0原物理下界仍为80。",
        "",
        "## C2 与网络实际贡献及单位时间收益",
        "",
        "统一比较同一 focused 联合谱目标（原交叉权重不变）。"
        "C2 时间包含全部候选和廉价检查，不只统计最优候选；"
        "网络时间包含 backward、QP、廉价拒绝和动态候选。",
        "",
        "|块|C2 下降量|C2 搜索秒|C2 下降/秒|网络下降量|网络秒|网络下降/秒|网络有效步数|",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in blocks:
        lines.append(
            f"|{r['block']}|{r['C2_loss_decrease']:.10g}|{r['C2_search_s']:.3f}|"
            f"{r['C2_decrease_per_s']:.8g}|{r['network_loss_decrease']:.10g}|"
            f"{r['network_s']:.3f}|{r['network_decrease_per_s']:.8g}|{r['network_updates']}|"
        )
    if not summary["network_update_goal_met"]:
        lines += [
            "",
            "**3–5次有效网络更新目标未完成，本轮仅2次。**"
            "两处网络局部搜索停止均保留完整梯度与拒绝记录。"
            f"廉价拒绝约束族：{failed_families}。"
            "这是现有方向搜索在既有保护下的局部停滞，不能解释为全局物理不可行。",
        ]
    lines += [
        "",
        f"C2 总贡献 {gain_c:.12g}，网络总贡献 {gain_n:.12g}；"
        f"C2 占比 {summary['C2_fraction']:.3%}。贡献和与首末实际 Loss 差一致，"
        f"误差 {summary['loss_telescope_error']:.3g}。",
        "",
        "## 实际 C2 候选",
        "",
        "各块增量相对该块输入 C2。先测试+0.006/+0.012，均通过且更大步长继续下降"
        "才扩张至+0.024；否则二分通过与失败区间。无数值导数用于更新。",
        "",
        "|块|ΔlogC2|实际C2|原Loss|联合谱Loss|Y10负谱|Y10回升|状态|秒|",
        "|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for r in candidates:
        m = r.get("after")
        numbers = (
            f"{m['joint_spectral_loss']:.10g}|{m['primary']['negative_count'][-1]}|"
            f"{m['primary']['rising_intervals'][-1]}"
            if m
            else "—|—|—"
        )
        lines.append(
            f"|{r['block']}|{r['delta_log_c2']:g}|{r['C2']:.12g}|"
            f"{r['initial']['original_loss']:.12g}|{numbers}|{r['status']}|{r['elapsed_s']:.3f}|"
        )
    lines += [
        "",
        "## 原训练 Loss 分块变化",
        "",
        "|块|块输入|C2/σ调整后|网络/σ调整后|",
        "|---:|---:|---:|---:|",
    ]
    for r in blocks:
        lines.append(
            f"|{r['block']}|{r['input_original_loss']:.12g}|"
            f"{r['post_C2_original_loss']:.12g}|{r['output_original_loss']:.12g}|"
        )
    lines += [
        "",
        "sigma0 仅用原训练 Loss 做廉价有界优化；每个 NN backward 内固定，"
        "不进入 BK 谱计算。C2 搜索不改变任何网络参数或 N0 数值。",
        "",
        "## 五个目标快度",
        "",
        "|MC|Y|负谱 before→after|floor before→after|回升 before→after|"
        "严格递减违规 before→after|平段 before→after|",
        "|---|---:|---|---|---|---|---|",
    ]
    comparisons = [(100000, initial, low)]
    if high["executed"]:
        comparisons.append((500000, high["before"], high["after"]))
    for budget, b, a in comparisons:
        for i, y in enumerate((2, 4, 6, 8, 10)):
            fields = (
                "negative_count",
                "floor_violations",
                "rising_intervals",
                "strict_violations",
                "flat_intervals",
            )
            lines.append(
                f"|{budget}|{y}|"
                + "|".join(f"{b['primary'][k][i]}→{a['primary'][k][i]}" for k in fields)
                + "|"
            )
    lines += [
        "",
        "## 实验性谱间排序",
        "",
        "窗口[2,11]、零margin、max+Top32+全窗口平方项保持；仅约束既有排序。",
        "",
        "|MC|排序|Loss before→after|违规点 before→after|log-k宽度 before→after|"
        "最大违规 before→after|",
        "|---|---|---|---|---|---|",
    ]
    for budget, b, a in comparisons:
        for pair in ("0_2", "2_4", "0_4", "0_6", "0_8", "0_10"):
            x, z = b["ordering"][pair], a["ordering"][pair]
            lines.append(
                f"|{budget}|{pair}|{x['loss']:.7g}→{z['loss']:.7g}|"
                f"{x['violations']}→{z['violations']}|{x['violation_width_logk']:.7g}→{z['violation_width_logk']:.7g}|"
                f"{x['maximum_violation']:.7g}→{z['maximum_violation']:.7g}|"
            )
    lines += [
        "",
        "## 计算与验收范围",
        "",
        f"总耗时 {status['total_s'] / 60:.2f} 分钟；最终 MC500000 复核次数 "
        f"{int(high['executed'])}，通过本轮改善/保护判据：{high.get('passed')}，"
        f"拒绝原因：{high.get('reasons')}。",
        "",
        f"初态原硬约束：{summary['initial_guards_pass']}；原Loss上限："
        f"{summary['original_loss_cap_pass']}。网络候选共{len(trials)}，"
        f"廉价拒绝{summary['network_cheap_rejections']}个，动态候选"
        f"{summary['network_dynamic_candidates']}个。停止原因：{status['stop']}。",
        "",
        "**仍存在的负谱/严格递减/排序违规均保留在上述表中；不能将改善称为全部物理通过。**"
        "C2梯度诊断、历史全量梯度复检、HERA重拟合、额外物理分析均未执行。"
        "原物理核、UV cut、积分定义、正式阈值及 acceptance_gate 保持不变。",
        "两个 C2 搜索块已达本次控制预算；六个候选均通过且继续下降，没有据此声称 C2 已到局部最优。",
        "",
        "完整 source、block输入、接受、拒绝、梯度、optimizer、C2/replay绑定和"
        "最终 checkpoint 均保存在本目录；大 .pt 文件仅本地保存。",
        "",
        "```bash",
        "PYTHONPATH=src:.testdeps:scripts python -u scripts/phase4_c2_priority.py",
        "```",
        "",
    ]
    (root / "RUN_REPORT.md").write_text("\n".join(lines))
    (root / "execution_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (root / "contributions.csv").open("w") as stream:
        keys = (
            "block",
            "C2_loss_decrease",
            "C2_search_s",
            "C2_decrease_per_s",
            "network_loss_decrease",
            "network_s",
            "network_decrease_per_s",
            "network_updates",
        )
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: r[k] for k in keys} for r in blocks)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].bar(["C2", "Network"], [gain_c, gain_n], color=["#2563eb", "#d97706"])
    axes[0].set(ylabel="Actual focused loss decrease", title="Total accepted decrease")
    axes[1].bar(["C2", "Network"], [gain_c / time_c, gain_n / time_n], color=["#2563eb", "#d97706"])
    axes[1].set(ylabel="Actual decrease / second", title="All block costs included")
    fig.savefig(root / "C2_network_efficiency.png", dpi=160)
    plt.close(fig)
    target = Path(__file__).resolve().parents[1] / "results/phase4_c2_priority"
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
            out = target / file.relative_to(root)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, out)
    manifest = {}
    for file in sorted(root.rglob("*")):
        if file.is_file() and file.name != "artifact_manifest.json":
            with file.open("rb") as stream:
                manifest[str(file.relative_to(root))] = dict(
                    bytes=file.stat().st_size,
                    sha256=hashlib.file_digest(stream, "sha256").hexdigest(),
                )
    for path in (root, target):
        (path / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(target / "RUN_REPORT.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
