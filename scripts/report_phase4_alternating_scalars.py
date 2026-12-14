"""Report actual alternating-block results without any BK/DIS reevaluation."""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from phase4_alternating_scalars import OUTPUT, SOURCE
from report_phase4_joint_scalars import plot


def load(path):
    return json.loads(path.read_text())


def run(root):
    status = load(root / "status.json")
    assert status["status"] == "complete_experimental"
    baseline = load(root / "baseline.json")
    searches = load(root / "C2_search.json")
    choice = load(root / "C2_choice.json")
    history = (
        load(root / "network/history.json") if (root / "network/history.json").exists() else []
    )
    before = baseline["objectives"]
    final_path = Path(history[-1]["path"]) if history else Path(choice["path"])
    low = load(final_path / "objectives.json")
    b = np.load(root / "baseline_full_spectra.npz")
    a = np.load(final_path / "full_spectra.npz")
    plot(
        root,
        b["spectrum"],
        a["spectrum"],
        b["k"],
        100000,
        after_label="alternating final / iteration19",
    )
    high = load(root / "high_budget_validation.json")
    hb = np.load(SOURCE / "final_500000/full_spectra.npz")
    ha = np.load(root / "final_500000/full_spectra.npz")
    plot(
        root,
        hb["spectrum"],
        ha["spectrum"],
        hb["k"],
        500000,
        after_label="alternating final / iteration19",
    )
    lines = [
        "# Experimental Phase4 分块交替优化实际结果",
        "",
        "从 b14a280、iteration16 的完整网络与原 SGD optimizer 接续。"
        "原 C2 梯度验证失败记录保留，本轮未执行 C2 有限差分、mask 诊断或 C2 梯度更新。",
        "",
        f"C2 候选真实 forward：{status['C2_candidate_forward_count']}（上限3）；"
        f"有效网络更新：{status['network_effective_updates']}。",
        "",
        "|量|原 iteration16|最终|",
        "|---|---:|---:|",
        f"|C2|0.6793682990014769|{status['final_scalars']['C2']:.17g}|",
        f"|sigma0|80.0000004|{status['final_scalars']['sigma0']:.17g}|",
        f"|原训练 Loss|2.2614702887377316|{status['original_loss']:.15g}|",
        f"|100k 联合谱 Loss|{before['joint_spectral_loss']:.12g}|"
        f"{low['joint_spectral_loss']:.12g}|",
        f"|100k 正性+严格递减 Loss|{before['primary']['total']:.12g}|"
        f"{low['primary']['total']:.12g}|",
        f"|500k 联合谱 Loss|{high['before']['joint_spectral_loss']:.12g}|"
        f"{high['after']['joint_spectral_loss']:.12g}|",
        "",
        "原训练 Loss 是原冻结 DIS 路径下的既有目标；不是重新计算的真实 HERA chi2。"
        "sigma0 的有界最优仍在80下界内侧，没有降低下界。",
        "",
        "## C2 无梯度候选",
        "",
        "网络及全部 N0 值保持逐位相同；三个增量均相对原 iteration16，而非累积增量。"
        "先检查原 Loss 和全部原初态硬约束，再执行一次 fresh adaptive BK。",
        "",
        "|ΔlogC2|C2|原 Loss|联合谱 Loss|正性+递减 Loss|Y10负谱|Y10回升|状态|秒|",
        "|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for rec in searches:
        m = rec.get("after")
        lines.append(
            f"|{rec['delta_log_c2']:g}|{rec['C2']:.12g}|"
            f"{rec['initial']['original_loss']:.12g}|"
            f"{m['joint_spectral_loss']:.10g}|{m['primary']['total']:.10g}|"
            f"{m['primary']['negative_count'][-1]}|{m['primary']['rising_intervals'][-1]}|"
            f"{rec['status']}|{rec['elapsed_s']:.3f}|"
        )
    lines += [
        "",
        "采用实际多目标保护均通过且联合谱 Loss 最低的候选。"
        "各候选完整排序 Loss、最大违规、宽度、全部初态证书和实际 C2/replay 绑定"
        "见 C2_search.json 及各 candidate_*/decision.json。",
        "",
        "## 固定标量的网络更新",
        "",
        "stage_cache 与 exact-zero skipping 保留；15914个网络参数参与同一次"
        "原 Loss+谱 Loss combined backward。接受候选图复用于下一梯度点。"
        "C2 无梯度，sigma0 在廉价审计前做有界 profiling，在 backward 中固定。",
        "",
        "|更新|原 Loss|联合谱 Loss|正性+递减 Loss|Y10负谱|Y10回升|"
        "预测联合下降|实际联合下降|rho|耗时秒|",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rec in history:
        m = rec["after"]
        lines.append(
            f"|{rec['update']}|{rec['original_after']:.12g}|"
            f"{m['joint_spectral_loss']:.10g}|{m['primary']['total']:.10g}|"
            f"{m['primary']['negative_count'][-1]}|{m['primary']['rising_intervals'][-1]}|"
            f"{rec['predicted_joint_decrease']:.8g}|{rec['actual_joint_decrease']:.8g}|"
            f"{rec['rho']:.6g}|{rec['elapsed_s']:.3f}|"
        )
    lines += [
        "",
        "## 五个目标快度",
        "",
        "|MC|Y|负谱 before→after|floor违规 before→after|回升 before→after|"
        "严格递减违规 before→after|平段 before→after|",
        "|---|---:|---|---|---|---|---|",
    ]
    for budget, u, v in ((100000, before, low), (500000, high["before"], high["after"])):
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
                + "|".join(f"{u['primary'][key][i]}→{v['primary'][key][i]}" for key in fields)
                + "|"
            )
    lines += [
        "",
        "## 实验性跨快度排序",
        "",
        "窗口仍为 [2,11] GeV，margin=0，max+Top32+全窗口平方项。不强制窗口之外排序、不增加1%间距。",
        "",
        "|MC|排序|Loss before→after|违规点 before→after|log-k违规宽度 before→after|"
        "最大违规 before→after|",
        "|---|---|---|---|---|---|",
    ]
    for budget, u, v in ((100000, before, low), (500000, high["before"], high["after"])):
        for pair in ("0_2", "2_4", "0_4", "0_6", "0_8", "0_10"):
            x, z = u["ordering"][pair], v["ordering"][pair]
            lines.append(
                f"|{budget}|{pair}|{x['loss']:.7g}→{z['loss']:.7g}|"
                f"{x['violations']}→{z['violations']}|"
                f"{x['violation_width_logk']:.7g}→{z['violation_width_logk']:.7g}|"
                f"{x['maximum_violation']:.7g}→{z['maximum_violation']:.7g}|"
            )
    decisions = [load(path) for path in (root / "network").glob("update_*/try_*/decision.json")]
    dynamic = [r for r in decisions if r["status"] in ("accepted_experimental", "rejected_dynamic")]
    gradients = [load(path) for path in (root / "network").glob("update_*/backward.json")]
    forward_s = sum(r["timing"]["bk_forward_s"] for r in searches if r["BK_forward_executed"])
    forward_s += sum(r["timing"]["bk_forward_s"] for r in dynamic)
    if choice["status"] != "selected_actual_C2_improvement" and gradients:
        forward_s += gradients[0]["timing"]["bk_forward_s"]
    backward_s = sum(r["timing"]["combined_backward_s"] for r in gradients)
    peak = max(r["timing"]["peak_allocated_bytes"] for r in gradients)
    summaries = dict(
        C2_forwards=len(searches),
        network_total_candidates=len(decisions),
        network_cheap_rejections=sum(
            r["status"] in ("rejected_initial", "rejected_prediction") for r in decisions
        ),
        network_overall_acceptance_rate=len(history) / len(decisions),
        network_dynamic_candidates=len(dynamic),
        network_effective_updates=len(history),
        network_dynamic_acceptance_rate=len(history) / len(dynamic),
        network_backward_count=len(gradients),
        BK_forward_s_before_final_validation=forward_s,
        combined_backward_s=backward_s,
        peak_allocated_bytes=peak,
        reused_accepted_graph=True,
        C2_gradient_updates=0,
        C2_diagnostics=0,
        final_500000_forward_count=1,
        total_s=status["total_s"],
        initial_hard_conditions_pass=status["initial_hard_constraints"]["passed"],
        original_loss_cap_pass=status["original_loss"] <= 2.2999,
        high_budget_pass=high["passed"],
        high_budget_reasons=high["reasons"],
        remaining_violations=True,
        acceptance_gate="unpassed_unchanged",
    )
    (root / "execution_summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    lines += [
        "",
        "## 实际计算与验收",
        "",
        f"网络动态候选 {len(dynamic)}，接受 {len(history)}，"
        f"接受率 {len(history) / len(dynamic):.1%}；"
        f"网络 combined backward {len(gradients)} 次；每个梯度点 BK 入口均为1次。",
        f"含廉价拒绝的网络候选共 {len(decisions)}，整体接受率 "
        f"{len(history) / len(decisions):.1%}。第3步4个廉价拒绝均触及原 Y0 曲率保护条件；"
        "未执行 BK，未放宽该条件。",
        f"C2搜索及网络候选的实际 BK forward 共 {forward_s:.3f}s，"
        f"combined backward 共 {backward_s:.3f}s；"
        f"总耗时 {status['total_s'] / 60:.2f} 分钟（包含唯一最终500000复核）。",
        f"网络梯度点峰值分配显存 {peak / 2**30:.3f} GiB。"
        "以上 forward 时间按实际新计算统计，没有把复用父轨迹的 timing 重复相加。",
        "",
        f"最终原初态硬约束：{status['initial_hard_constraints']['passed']}；"
        f"原训练 Loss≤2.2999：{status['original_loss'] <= 2.2999}。",
        f"唯一 MC500000/seed7 最终复核：{'通过本轮保护/改善判据' if high['passed'] else '失败'}；"
        f"拒绝原因：{high['reasons']}。",
        "",
        "**仍有 Y10 负谱/回升及实验性排序违规，不能宣称全部谱条件通过。**"
        "原严格梯度 acceptance_gate 未改变，既有 C2 方向检查仍为失败。"
        "本轮未使用其梯度训练 C2，也未新增对应诊断。",
        "",
        "没有 HERA 重拟合、额外 seed、核分解、径向分析或中间快度优化。"
        "最终 checkpoint 同时保存原结构的 legacy model_state 和精确 joint_state。",
        "",
        "```bash",
        "PYTHONPATH=src:.testdeps:scripts python -u "
        "scripts/phase4_alternating_scalars.py --updates 3",
        "```",
        "",
    ]
    (root / "RUN_REPORT.md").write_text("\n".join(lines))
    with (root / "C2_candidates.csv").open("w") as file:
        columns = ("candidate", "delta_log_c2", "C2", "sigma0", "status", "elapsed_s")
        writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: r[key] for key in columns} for r in searches)
    target = Path(__file__).resolve().parents[1] / "results/phase4_alternating_scalars"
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
            with file.open("rb") as stream:
                manifest[str(file.relative_to(root))] = dict(
                    bytes=file.stat().st_size,
                    sha256=hashlib.file_digest(stream, "sha256").hexdigest(),
                )
    for dest in (root, target):
        (dest / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(target / "RUN_REPORT.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
