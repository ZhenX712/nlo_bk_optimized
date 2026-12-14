"""Report measured automatic cheap-margin/C2 cycles without extra BK work."""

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
from phase4_margin_cycles import OUTPUT
from report_phase4_joint_scalars import plot


def load(path):
    return json.loads(path.read_text())


def run(root):
    status = load(root / "status.json")
    assert status["status"] == "complete_experimental"
    meta = load(root / "input_provenance.json")
    history = load(root / "history.json") if (root / "history.json").exists() else []
    trials = load(root / "trials.json") if (root / "trials.json").exists() else []
    initial = load(root / "initial_objectives.json")
    initial_audit = load(root / "initial_audit.json")
    repeat = load(root / "original_loss_repeatability.json")
    high = status["high_budget"]
    summaries = [load(path) for path in sorted(root.glob("cycle_*/cheap_summary.json"))]
    records = []
    for cycle in sorted(root.glob("cycle_*")):
        if (cycle / "cheap_candidates.json").exists():
            records += [(cycle.name, row) for row in load(cycle / "cheap_candidates.json")]
    lines = [
        "# Experimental automatic Phase4 margin/C2 cycles",
        "",
        "从57dbc21、phase4_fit_margin/final.pt（iteration22）恢复。15914个网络参数、"
        "完整optimizer、C2、sigma0及原训练配置恢复；未使用历史BK梯度。",
        "",
        f"主预算通过循环：{len(history)}；最终500000复核通过：{high['passed']}；"
        f"停止原因：{status['stop']}。",
        "",
        "## 安全余量与廉价联合方向",
        "",
        f"起点原训练Loss重复计算8次，实测极差{repeat['spread']:.12g}。数值余量下限"
        f"{repeat['numerical_floor']:.12g}。搜索另保留候选可用拟合余量的1%，"
        "这部分是保守优化预算，与实测重复性误差分别记录；不是新增物理阈值。"
        "实际候选必须同时通过内部搜索上限及原正式2.2999上限。",
        "",
        "复用原非线性曲率保护、顺序QP重线性化、原网络度量及正定振幅度量。"
        "全部原初态gamma、正性、严格递减、曲率和输入域审计保持。",
        "",
        "廉价联合方向在原训练模型的拟合边界上计算"
        "dLoss/dtheta ÷ dLoss/dlog(C2)，作为负log(C2上界)的局部下降方向。"
        "它不包含真实BK的C2解析梯度；扩大上界与否由重新sigma0 profiling、"
        "实际局部可行范围及初态非线性审计决定。",
        "",
        "|循环|廉价候选|可行候选|固定原C2时最小原Loss|选定C2|保留拟合余量|选定方向|廉价秒|",
        "|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for i, row in enumerate(summaries, 1):
        q = row["selected"]
        lines.append(
            f"|{i}|{row['checks']}|{row['feasible']}|{row['best_original_loss']:.12g}|"
            f"{q['C2'] if q else None}|{q['reserve']['total'] if q else None}|"
            f"{q['direction_objective'] if q else None}|{row['seconds']:.3f}|"
        )
    lines += [
        "",
        "## 实际主预算循环",
        "",
        "每轮仅一次MC=100000、seed=7、Ymax=10真实动态BK候选。"
        "Y=2/4/6/8/10正性与严格递减、[2,11]零margin三组排序及其他已满足排序保护保持。",
        "",
        "|迭代|C2|sigma0|原Loss|曲率保护最大残差|联合谱Loss|Y10负谱|Y10回升|BK秒|状态|",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    lines.append(
        f"|22|{meta['initial']['C2']:.12g}|{meta['initial']['sigma0']:.12g}|"
        f"{initial_audit['original_loss']:.12g}|{initial_audit['residual_max']['log_curvature_nonpositive_Y0']:.9g}|"
        f"{initial['joint_spectral_loss']:.12g}|{initial['primary']['negative_count'][-1]}|"
        f"{initial['primary']['rising_intervals'][-1]}|0|复用已验证起点|"
    )
    for row in trials:
        a = row["after"]
        lines.append(
            f"|{row['iteration']}|{row['C2']:.12g}|{row['sigma0']:.12g}|"
            f"{row['initial']['original_loss']:.12g}|"
            f"{row['initial']['residual_max']['log_curvature_nonpositive_Y0']:.9g}|"
            f"{a['joint_spectral_loss']:.12g}|{a['primary']['negative_count'][-1]}|"
            f"{a['primary']['rising_intervals'][-1]}|{row['forward_seconds']:.3f}|{row['status']}|"
        )
    lines += [
        "",
        "## 五快度与三组排序",
        "",
        "|MC|Y|负谱前→后|floor前→后|回升前→后|严格递减违规前→后|平段前→后|",
        "|---:|---:|---|---|---|---|---|",
    ]
    comparisons = [(100000, initial, status["final_metrics"])]
    if high["executed"]:
        comparisons.append((500000, high["before"], high["after"]))
    for mc, b, a in comparisons:
        for i, y in enumerate((2, 4, 6, 8, 10)):
            cols = [
                f"{b['primary'][name][i]}→{a['primary'][name][i]}"
                for name in (
                    "negative_count",
                    "floor_violations",
                    "rising_intervals",
                    "strict_violations",
                    "flat_intervals",
                )
            ]
            lines.append(f"|{mc}|{y}|" + "|".join(cols) + "|")
    lines += [
        "",
        "|MC|排序|Loss前→后|违规点前→后|log-k宽度前→后|最大违规前→后|",
        "|---:|---|---|---|---|---|",
    ]
    for mc, b, a in comparisons:
        for pair in ("0_2", "2_4", "0_4", "0_6", "0_8", "0_10"):
            x, y = b["ordering"][pair], a["ordering"][pair]
            lines.append(
                f"|{mc}|{pair}|{x['loss']:.8g}→{y['loss']:.8g}|"
                f"{x['violations']}→{y['violations']}|"
                f"{x['violation_width_logk']:.8g}→{y['violation_width_logk']:.8g}|"
                f"{x['maximum_violation']:.8g}→{y['maximum_violation']:.8g}|"
            )
    lines += [
        "",
        "## 拒绝、未完成项与成本",
        "",
        f"廉价候选共{len(records)}次；"
        "初态硬约束拒绝"
        f"{sum(not row['actual_initial_audit']['passed'] for _, row in records)}次，"
        "原训练Loss超限拒绝"
        f"{sum(not row['actual_initial_audit']['chi2_cap_pass'] for _, row in records)}次。"
        "所有候选、QP预测及实际残差、未选点、拒绝点均保留；廉价中间状态为provisional。",
        f"真实主预算候选forward {status['true_candidate_forwards']}次；"
        f"最终500000 forward {status['high_budget_forwards']}次；"
        f"BK backward {status['BK_backwards']}次。",
        f"实际进程总耗时{status['total_seconds']:.3f}s。"
        f"最终高预算拒绝原因：{high.get('reasons', [])}。",
        f"梯度后备路径状态：{status['gradient_fallback']}。",
        "",
        "每轮主预算通过点的完整checkpoint独立保存。中间循环未单独做500000点复核，"
        "最终点才做一次；高预算通过只表示现有改善/保护判据通过。",
        "原SGD optimizer完整保留；廉价更新使用顺序QP，没有伪造SGD动量更新。"
        "当前点没有新BK梯度，checkpoint明确置空，历史梯度未用于预测。",
        "",
        "原正式物理核、UV cut、积分定义、阈值和acceptance_gate未改变；历史gate仍未通过。"
        "原训练Loss使用原冻结DIS模型，不代表新计算的真实HERA chi2。"
        "没有正间距排序分支，也没有额外快度约束。",
        "",
        "```bash",
        "PYTHONPATH=src:.testdeps:scripts python -u scripts/phase4_margin_cycles.py",
        "PYTHONPATH=src:.testdeps:scripts python scripts/verify_phase4_margin_cycles.py",
        "PYTHONPATH=src:.testdeps:scripts python scripts/report_phase4_margin_cycles.py",
        "```",
        "",
    ]
    (root / "RUN_REPORT.md").write_text("\n".join(lines))
    rows = []
    for row in trials:
        r = dict(
            iteration=row["iteration"],
            C2=row["C2"],
            sigma0=row["sigma0"],
            original_loss=row["initial"]["original_loss"],
            joint_spectral_loss=row["after"]["joint_spectral_loss"],
            curvature_residual=row["initial"]["residual_max"]["log_curvature_nonpositive_Y0"],
            BK_seconds=row["forward_seconds"],
            total_seconds=row["seconds"],
            status=row["status"],
        )
        for i, y in enumerate((2, 4, 6, 8, 10)):
            for name in (
                "negative_count",
                "floor_violations",
                "rising_intervals",
                "strict_violations",
                "flat_intervals",
            ):
                r[f"Y{y}_{name}"] = row["after"]["primary"][name][i]
        for pair in ("0_2", "2_4", "0_4"):
            for name in ("loss", "violations", "violation_width_logk"):
                r[f"{pair}_{name}"] = row["after"]["ordering"][pair][name]
        rows.append(r)
    if rows:
        with (root / "cycles.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    points = [(22, meta["initial"]["C2"], initial["joint_spectral_loss"])]
    points += [(r["iteration"], r["C2"], r["after"]["joint_spectral_loss"]) for r in history]
    a = np.asarray(points)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    axes[0].plot(a[:, 0], a[:, 2], "o-")
    axes[0].set(xlabel="Accepted primary-budget iteration", ylabel="Joint spectral loss")
    axes[1].plot(a[:, 1], a[:, 2], "o-")
    axes[1].set(xlabel="C2", ylabel="Joint spectral loss")
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.savefig(root / "loss_iteration_C2.png", dpi=160)
    plt.close(fig)
    before = np.load(Path(meta["initial_low_archive"]) / "full_spectra.npz")
    after = np.load(Path(status["final_low_archive"]) / "full_spectra.npz")
    plot(
        root,
        before["spectrum"],
        after["spectrum"],
        before["k"],
        100000,
        before_label="Iteration22",
        after_label=f"Iteration{status['final_iteration']}",
    )
    if high["executed"]:
        b = np.load(Path(meta["initial_high_archive"]) / "full_spectra.npz")
        a = np.load(root / "final_500000/full_spectra.npz")
        plot(
            root,
            b["spectrum"],
            a["spectrum"],
            b["k"],
            500000,
            before_label="Iteration22",
            after_label=f"Iteration{status['final_iteration']}",
        )
    target = Path(__file__).resolve().parents[1] / "results/phase4_margin_cycles"
    target.mkdir(parents=True, exist_ok=True)
    for file in root.rglob("*"):
        if (
            file.is_file()
            and file.name != "amplitude_jacobian.npz"
            and file.suffix in {".json", ".npz", ".png", ".csv", ".log", ".md", ".txt"}
        ):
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
    for folder in (root, target):
        (folder / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(target / "RUN_REPORT.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
