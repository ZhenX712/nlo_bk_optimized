"""Artifact-only report of the frozen-network profiled C2 continuation."""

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
from phase4_c2_frozen import OUTPUT
from report_phase4_joint_scalars import plot


def load(path):
    return json.loads(path.read_text())


def run(root):
    s = load(root / "status.json")
    assert s["status"] == "complete_experimental"
    m = load(root / "input_provenance.json")
    initial = load(root / "initial_objectives.json")
    low = s["final_low_objectives"]
    high = s["final_high_budget"]
    interval = load(root / "local_feasible_interval.json")
    cheap = load(root / "cheap_feasibility.json")
    blocks = load(root / "blocks.json")
    candidates = []
    for file in sorted(root.glob("block_*/candidates.json")):
        candidates += load(file)
    before = np.load(root / "initial_full_spectra.npz")
    after = np.load(Path(s["final_low_archive"]) / "full_spectra.npz")
    plot(
        root,
        before["spectrum"],
        after["spectrum"],
        before["k"],
        100000,
        before_label="iteration21 / C2=0.717063",
        after_label="Frozen NN / final C2",
    )
    if high["executed"]:
        b = np.load(Path(m["source_high_archive"]) / "full_spectra.npz")
        a = np.load(root / "final_500000/full_spectra.npz")
        plot(
            root,
            b["spectrum"],
            a["spectrum"],
            b["k"],
            500000,
            before_label="iteration21 / C2=0.717063",
            after_label="Frozen NN / final C2",
        )
    x = np.asarray([r["C2"] for r in cheap])
    fit = np.asarray([r["initial"]["original_loss"] for r in cheap])
    order = np.argsort(x)
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.plot(x[order], fit[order], ".-", lw=1, ms=3, label="Original model, sigma0 profiled")
    ax.axhline(2.2999, color="#dc2626", ls="--", label="Unchanged cap 2.2999")
    ax.axvline(s["final_scalars"]["C2"], color="#059669", label="Final C2")
    ax.set(
        xlabel="C2 (fixed network)",
        ylabel="Original training loss",
        title="Checked local feasibility",
    )
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    fig.savefig(root / "profiled_feasibility.png", dpi=160)
    plt.close(fig)
    probe = (
        load(root / "cheap_network_probe/result.json")
        if (root / "cheap_network_probe/result.json").exists()
        else None
    )
    summary = dict(
        network_updates=0,
        BK_backwards=0,
        C2_gradient_updates=0,
        cheap_model_evaluations=len(cheap),
        cheap_model_s=sum(r["seconds"] for r in cheap),
        true_C2_forwards=len(candidates),
        max_forwards_per_block=max((r["true_forwards"] for r in blocks), default=0),
        final_500000_count=int(high["executed"]),
        high_budget_pass=high.get("passed"),
        total_s=s["total_s"],
        loss_decrease=initial["joint_spectral_loss"] - low["joint_spectral_loss"],
        final_C2=s["final_scalars"]["C2"],
        final_sigma0=s["final_scalars"]["sigma0"],
        original_loss=s["original_loss"],
        original_loss_cap=2.2999,
        remaining_original_loss_margin=2.2999 - s["original_loss"],
        static_initial_guards_pass=s["initial_hard_conditions"]["passed"],
        stop=s["stop"],
        virtual_network_probe=probe is not None,
        acceptance_gate="unpassed_unchanged",
    )
    lines = [
        "# Experimental Phase4 frozen-network C2 search",
        "",
        "从 56b10e4、phase4_c2_priority/final.pt（iteration21）接续。"
        "本轮网络、全部N0、原optimizer保持冻结；仅C2和原范围内sigma0变化。",
        "",
        "|量|原始|最终|",
        "|---|---:|---:|",
        f"|C2|{m['initial_scalars']['C2']:.17g}|{s['final_scalars']['C2']:.17g}|",
        f"|sigma0|{m['initial_scalars']['sigma0']:.17g}|{s['final_scalars']['sigma0']:.17g}|",
        f"|原训练Loss|{load(root / 'initial_audit.json')['original_loss']:.15g}|"
        f"{s['original_loss']:.15g}|",
        f"|100k联合谱Loss|{initial['joint_spectral_loss']:.12g}|{low['joint_spectral_loss']:.12g}|",
        f"|100k正性+递减Loss|{initial['primary']['total']:.12g}|{low['primary']['total']:.12g}|",
        "",
        "原训练Loss使用原冻结DIS模型，不代表重新计算的真实HERA chi2。"
        "正式上限2.2999、sigma0下界80和全部原初态保护均未改变。",
        "",
        "## 廉价局部可行范围",
        "",
        f"当前固定网络、sigma0有界优化后的检查范围约为"
        f"C2=[{interval['lower']['C2']:.12g}, {interval['upper']['C2']:.12g}]。"
        f"上边界内侧测试值为 {interval['upper']['safe_C2']:.17g}。",
        "",
        "这是当前网络下经扩张、二分检查的局部分支，不是任意网络的物理C2范围，"
        "也不是全连续区间的数学可行证书。每个真实BK候选仍重新执行全部原初态审计。"
        "安全内缩只用4倍已测log-C2二分宽度，未修改原训练Loss上限。",
        "",
        f"廉价原模型评估 {len(cheap)} 次，总计 {summary['cheap_model_s']:.3f}s；"
        "所有通过/失败及sigma0优化结果保存在cheap_feasibility.json。",
        "",
        "## 实际BK候选",
        "",
        "|块|请求ΔlogC2|实际ΔlogC2|C2|原Loss|联合谱Loss|Y10负谱|Y10回升|状态|秒|",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for r in candidates:
        a = r["after"]
        lines.append(
            f"|{r['block']}|{r['requested_delta_log_c2']:g}|{r['actual_delta_log_c2']:.10g}|"
            f"{r['C2']:.12g}|{r['initial']['original_loss']:.12g}|{a['joint_spectral_loss']:.10g}|"
            f"{a['primary']['negative_count'][-1]}|{a['primary']['rising_intervals'][-1]}|"
            f"{r['status']}|{r['seconds']:.3f}|"
        )
    lines += [
        "",
        "超出廉价可行上界的扩张会截到已检查的边界内侧，"
        "不会对明显违反拟合上限的请求执行BK。每块最多3次真实forward。",
        "",
        "## 五个指定快度",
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
        "原[2,11]窗口、零margin、max+Top32+全窗口平方项保持。",
        "",
        "|MC|排序|Loss before→after|违规点 before→after|log-k宽度 before→after|"
        "最大违规 before→after|",
        "|---|---|---|---|---|---|",
    ]
    for budget, b, a in comparisons:
        for pair in ("0_2", "2_4", "0_4", "0_6", "0_8", "0_10"):
            u, v = b["ordering"][pair], a["ordering"][pair]
            lines.append(
                f"|{budget}|{pair}|{u['loss']:.7g}→{v['loss']:.7g}|"
                f"{u['violations']}→{v['violations']}|{u['violation_width_logk']:.7g}→{v['violation_width_logk']:.7g}|"
                f"{u['maximum_violation']:.7g}→{v['maximum_violation']:.7g}|"
            )
    lines += [
        "",
        "## 拟合边界与廉价网络方向检查",
        "",
        f"停止原因：{s['stop']}。最终原训练Loss距离2.2999尚有"
        f"{summary['remaining_original_loss_margin']:.10g}。未因为此边界改变任何阈值。",
    ]
    if probe:
        lines += [
            "",
            "仅执行一次虚拟网络QP：工作集纳入原Y0曲率全行，"
            "使用当前原训练Loss梯度寻找数据下降方向。未计算或使用当前C2的BK梯度，"
            "未接受网络更新。所有参数及optimizer随后恢复。",
            "",
            f"初态和原Loss检查通过：{probe['passed_initial_and_cap']}；"
            f"原Loss {probe['original_before']:.12g}→{probe['original_after']:.12g}。"
            "其BK谱影响未测试，不能作为已验证的网络更新。",
            "",
            "该方向的原Y0曲率保护残差为 "
            f"{probe['initial']['residual_max']['log_curvature_nonpositive_Y0']:.12g}，"
            "超过现有保护上限0，因此拒绝。所有499行曲率约束均已纳入工作集，"
            "其中6行near-active；本轮没有放宽保护余量，也未据此宣称物理不可行。",
        ]
    lines += [
        "",
        "## 验收与成本",
        "",
        f"实际C2候选forward {len(candidates)} 次；最终500000复核 "
        f"{int(high['executed'])} 次，改善/保护判据通过：{high.get('passed')}，"
        f"拒绝原因：{high.get('reasons')}。总耗时{s['total_s'] / 60:.2f}分钟。",
        "",
        "网络更新0次，真实BK backward0次，C2解析梯度更新/诊断0次。"
        "原物理核、UV cut、积分定义、正式阈值和acceptance_gate未修改。"
        "仍存在的Y10与排序违规见表；不宣称全部恢复。",
        "",
        "final.pt保留原网络/optimizer、完整N0和网格及当前标量。"
        "如保留源梯度，它只对应源C2=0.7170627787883473，不是最终新C2的梯度。",
        "",
        "```bash",
        "PYTHONPATH=src:.testdeps:scripts python -u scripts/phase4_c2_frozen.py",
        "PYTHONPATH=src:.testdeps:scripts python scripts/report_phase4_c2_frozen.py",
        "```",
        "",
    ]
    (root / "RUN_REPORT.md").write_text("\n".join(lines))
    (root / "execution_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (root / "candidates.csv").open("w") as stream:
        keys = (
            "block",
            "candidate",
            "requested_delta_log_c2",
            "actual_delta_log_c2",
            "C2",
            "sigma0",
            "status",
            "seconds",
        )
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: r[key] for key in keys} for r in candidates)
    target = Path(__file__).resolve().parents[1] / "results/phase4_c2_frozen"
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
    for directory in (root, target):
        (directory / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(target / "RUN_REPORT.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
