"""Artifact-only summary of cheap feasible fitting and coupled C2 validation."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from phase4_fit_margin import OUTPUT, SOURCE
from report_phase4_joint_scalars import plot


def load(path):
    return json.loads(path.read_text())


def run(root):
    status = load(root / "status.json")
    cheap = load(root / "cheap_candidates.json")
    summary = load(root / "cheap_summary.json")
    profiles = load(root / "profiles.json")
    initial = load(root / "initial_audit.json")
    prior = load(SOURCE / "status.json")
    old_diag = load(root / "old_direction_diagnostic.json")
    trials = load(root / "coupled_candidates.json")
    selected, high = status["selected"], status["high_budget"]
    total = status["coupled_phase_seconds"] + status["cheap_phase_seconds"]
    lines = [
        "# Experimental Phase4 fit-margin restoration",
        "",
        "从5c9ddb0、phase4_c2_frozen/final.pt（iteration21）恢复15914个网络参数、"
        "完整optimizer及当前C2。旧C2的历史BK梯度未用于任何方向或下降预测。",
        "",
        "## 廉价恢复与曲率保护",
        "",
        f"原训练Loss在固定C2=0.7508880209083632下由{summary['original_loss']:.15g}"
        f"降至{summary['best_loss']:.15g}。检查{len(cheap)}个网络候选（上限30）；"
        f"其中{sum(r['feasible'] for r in cheap)}个通过全部原初态审计，"
        f"{summary['provisional_data_updates']}次降低当时最好拟合Loss。"
        "这些中间状态均保存为provisional，不作为已验证的BK谱更新。",
        "",
        "旧方向的线性预测最大残差为"
        f"{old_diag['maximum_predicted_residual']:.12g}，实际曲率残差为"
        f"{old_diag['recorded_actual_curvature_maximum']:.12g}。"
        "同一最坏行位于k≈97.2747，已在原active集合内；问题不能归结为漏加工作集。"
        "该偏差尚未分离非线性与FP64求值误差的贡献，本轮未开展大规模多精度分解，"
        "不将其全部归因于解析梯度错误或纯二阶曲率。",
        "",
        "保留原30×(曲率+0.01)≤0保护。新增0.005/0.01/0.02的内部目标余量"
        "仅用于搜索，正式阈值及原保护均未放宽。失败点重新线性化，"
        "重求QP；没有反复沿旧方向盲目缩步。每个实际候选均重新执行完整非线性审计。",
        "",
        "|候选|方法|原Loss|预测曲率最大残差|实际曲率最大残差|初态通过|改善最好拟合|参数变化L2|N0变化L2|",
        "|---:|---|---:|---:|---:|---|---|---:|---:|",
    ]
    for row in cheap:
        predicted = (
            row["predicted"]["predicted_curvature_maximum"]
            if row["predicted"] is not None
            else old_diag["maximum_predicted_residual"]
        )
        lines.append(
            f"|{row['index']}|{row['label']}|"
            f"{row['actual_initial_audit']['original_loss']:.12g}|"
            f"{predicted:.9g}|{row['curvature_maximum']:.9g}|"
            f"{row['feasible']}|{row['improved_best_data']}|"
            f"{row['parameter_norm_from_source']:.7g}|{row['amplitude_norm_from_source']:.7g}|"
        )
    lines += [
        "",
        "网络欧氏度量及物理振幅度量均在全部15914参数空间求方向。振幅度量为"
        "H=JᵀJ+λI，J=dN0/dtheta（571×15914），相对正则化1e-6、"
        "条件数1000001；正则化仅用于优化度量。完整J保存在本地归档。",
        "",
        "## C2可行范围",
        "",
        "sigma0在原物理范围内有界优化；本轮仍停留在80附近。"
        "区间为当前网络的局部检查分支，不是全连续域的数学证书。"
        "每个真实BK候选前均重复初态及原Loss审计。",
        "",
        "|网络候选|固定旧C2时原Loss|局部C2上边界|安全内侧值|相对原C2的增加|",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in profiles:
        lines.append(
            f"|{row['cheap_index']}|{row['original_loss_at_fixed_C2']:.12g}|"
            f"{row['interval']['upper']['C2']:.12g}|{row['C2']:.12g}|"
            f"{row['actual_upper_increase']:.9g}|"
        )
    lines += [
        "",
        "## 真实动态BK组合验证",
        "",
        "MC=100000、seed=7、Ymax=10。仅约束Y=2/4/6/8/10，"
        "保留原正性、严格递减、[2,11]窗口三组排序及其他已满足排序保护，零margin。",
        "",
        "|BK候选|网络候选|C2|原Loss|联合谱Loss|Y10负谱|Y10回升|拒绝原因|秒|",
        "|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for row in trials:
        a = row["after"]
        lines.append(
            f"|{row['index']}|{row['cheap_index']}|{row['C2']:.12g}|"
            f"{row['initial']['original_loss']:.12g}|{a['joint_spectral_loss']:.12g}|"
            f"{a['primary']['negative_count'][-1]}|{a['primary']['rising_intervals'][-1]}|"
            f"{', '.join(row['reasons']) or '无'}|{row['seconds']:.3f}|"
        )
    if selected:
        b = prior["final_low_objectives"]
        a = selected["after"]
        comparisons = [(100000, b, a)]
        if high["executed"]:
            comparisons.append((500000, high["before"], high["after"]))
        lines += [
            "",
            "|MC|Y|负谱前→后|floor前→后|回升前→后|严格递减违规前→后|平段前→后|",
            "|---:|---:|---|---|---|---|---|",
        ]
        for mc, before, after in comparisons:
            for i, y in enumerate((2, 4, 6, 8, 10)):
                columns = [
                    f"{before['primary'][name][i]}→{after['primary'][name][i]}"
                    for name in (
                        "negative_count",
                        "floor_violations",
                        "rising_intervals",
                        "strict_violations",
                        "flat_intervals",
                    )
                ]
                lines.append(f"|{mc}|{y}|" + "|".join(columns) + "|")
        lines += [
            "",
            "|MC|排序|Loss前→后|违规点前→后|log-k违规宽度前→后|",
            "|---:|---|---|---|---|",
        ]
        for mc, before, after in comparisons:
            for name in ("0_2", "2_4", "0_4", "0_6", "0_8", "0_10"):
                x, y = before["ordering"][name], after["ordering"][name]
                lines.append(
                    f"|{mc}|{name}|{x['loss']:.8g}→{y['loss']:.8g}|"
                    f"{x['violations']}→{y['violations']}|"
                    f"{x['violation_width_logk']:.8g}→{y['violation_width_logk']:.8g}|"
                )
        before_npz = np.load(Path(prior["final_low_archive"]) / "full_spectra.npz")
        after_npz = np.load(Path(selected["path"]) / "full_spectra.npz")
        plot(
            root,
            before_npz["spectrum"],
            after_npz["spectrum"],
            before_npz["k"],
            100000,
            before_label="Source / C2=0.750888",
            after_label="Fit-restored NN + C2",
        )
        if high["executed"]:
            bn = np.load(SOURCE / "final_500000/full_spectra.npz")
            an = np.load(root / "final_500000/full_spectra.npz")
            plot(
                root,
                bn["spectrum"],
                an["spectrum"],
                bn["k"],
                500000,
                before_label="Source / C2=0.750888",
                after_label="Fit-restored NN + C2",
            )
    lines += [
        "",
        "## 接受、失败与成本",
        "",
        f"最终接受：{status['accepted']}；唯一500000点复核通过：{high['passed']}。"
        f"拒绝原因：{high.get('reasons', [])}。",
        "",
        f"廉价恢复{status['cheap_phase_seconds']:.3f}s；C2 profiling及真实BK阶段"
        f"{status['coupled_phase_seconds']:.3f}s；两阶段已计时耗时{total:.3f}s"
        "（不含两阶段间编写代码与报告的时间；首次线性诊断及导入修复未单独计时）。",
        f"真实候选forward {status['real_candidate_forwards']}次，最终500000复核"
        f"{status['high_budget_forwards']}次，真实BK backward 0次，C2解析梯度更新0次。",
        "",
        "原始optimizer完整恢复并保留；本轮是顺序QP直接参数更新，没有执行SGD step，"
        "未将旧动量冒充本轮更新的动量。最终点没有重新计算BK梯度；"
        "旧梯度只存在源checkpoint中，不用于最终点预测。",
        "",
        "所有廉价拒绝点、可行但拟合未改善的点和BK拒绝点均保留。"
        "首次引导脚本导入顺序错误已记录在failures.json，发生于候选与BK计算前，随后修复。",
        "",
        "原物理核、UV cut、积分定义、正式阈值及acceptance_gate均未改变。"
        "acceptance_gate保持历史未通过。未重新计算真实HERA chi2，"
        "原训练Loss仍是原冻结DIS模型目标。不宣称全谱物理验收通过。",
        "",
        "```bash",
        "PYTHONPATH=src:.testdeps:scripts python -u scripts/phase4_fit_margin.py --phase cheap",
        "PYTHONPATH=src:.testdeps:scripts python -u scripts/phase4_fit_margin.py --phase coupled",
        "PYTHONPATH=src:.testdeps:scripts python scripts/report_phase4_fit_margin.py",
        "```",
        "",
    ]
    (root / "RUN_REPORT.md").write_text("\n".join(lines))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    indices = [r["index"] for r in cheap]
    axes[0].plot(indices, [r["actual_initial_audit"]["original_loss"] for r in cheap], ".-")
    axes[0].axhline(initial["original_loss"], ls="--", c="gray")
    axes[0].set(
        xlabel="Cheap candidate", ylabel="Original training loss", title="Fixed C2 fit restoration"
    )
    axes[1].plot(indices, [r["curvature_maximum"] for r in cheap], ".-")
    axes[1].axhline(0, ls="--", c="red")
    axes[1].set(
        xlabel="Cheap candidate", ylabel="Unchanged protected residual", title="Y0 curvature guard"
    )
    fig.savefig(root / "cheap_restoration.png", dpi=160)
    plt.close(fig)
    target = Path(__file__).resolve().parents[1] / "results/phase4_fit_margin"
    target.mkdir(parents=True, exist_ok=True)
    excluded = {"amplitude_jacobian.npz"}
    for file in root.rglob("*"):
        if (
            file.is_file()
            and file.name not in excluded
            and file.suffix in {".json", ".npz", ".png", ".log", ".md", ".txt"}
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
    for directory in (root, target):
        (directory / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(target / "RUN_REPORT.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
