"""CPU-only measured report and archival checks for joint history continuation."""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from report_phase2_spectral_continuation import digest, identical, verify_archives
from report_phase2_spectral_restoration import signed_zoom
from report_phase4_joint_scalars import plot


def load(path):
    return json.loads(path.read_text())


def report(root):
    status = load(root / "status.json")
    assert status["status"] == "complete_experimental"
    meta = load(root / "input_provenance.json")
    history, trials, grads = [
        load(root / (name + ".json")) for name in ("history", "trials", "gradient_records")
    ]
    # A controlled interruption may fall between a complete per-candidate write
    # and the aggregate JSON write. Recover only already-complete decisions.
    recovered = []
    for p in sorted(root.glob("update_*/candidate_*/decision.json")):
        entry = load(p)
        if entry not in trials:
            trials.append(entry)
            recovered.append(str(p))
    if recovered:
        shutil.copy2(root / "trials.json", root / "trials_before_archive_verification.json")
        (root / "trials.json").write_text(json.dumps(trials, indent=2) + "\n")
        old_count = status["BK_candidate_forwards"]
        status["BK_candidate_forwards"] = sum(r["BK_forward"] for r in trials)
        (root / "status.json").write_text(json.dumps(status, indent=2) + "\n")
        (root / "aggregate_log_reconciliation.json").write_text(
            json.dumps(
                dict(
                    recovered_complete_decisions=recovered,
                    before_forward_count=old_count,
                    after_forward_count=status["BK_candidate_forwards"],
                    new_numerical_evaluations=0,
                ),
                indent=2,
            )
            + "\n"
        )
    markers = set((root / "run.log").read_text().splitlines())
    for g in grads:
        marker = "START_REAL_FORWARD " + str(Path(g["gradient_file"]).parent)
        g["reused_accepted_graph"] = marker not in markers
    status["gradient_forwards"] = sum(not g["reused_accepted_graph"] for g in grads)
    (root / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    (root / "native_call_verification.json").write_text(
        json.dumps(
            dict(
                candidate_forwards=sum(r["BK_forward"] for r in trials),
                gradient_forwards=status["gradient_forwards"],
                backwards=len(grads),
                backward_with_accepted_graph=sum(g["reused_accepted_graph"] for g in grads),
                final_high_forwards=int(status["high"]["executed"]),
                source="Complete candidate decisions and START_REAL_FORWARD markers",
            ),
            indent=2,
        )
        + "\n"
    )
    final_path = root / (
        "final.pt" if status["high"]["passed"] else "failed_high_budget_candidate.pt"
    )
    final = torch.load(final_path, map_location="cpu", weights_only=False)
    last = torch.load(root / "last.pt", map_location="cpu", weights_only=False)
    assert identical(final["joint_state"], last["joint_state"])
    if (
        final["history_extrapolation_controller"].keys()
        != last["history_extrapolation_controller"].keys()
    ):
        backup = root / "final_before_controller_metadata.pt"
        assert not backup.exists()
        shutil.copy2(final_path, backup)
        final["history_extrapolation_controller"] = last["history_extrapolation_controller"]
        torch.save(final, final_path)
        (root / "controller_metadata_verification.json").write_text(
            json.dumps(
                dict(
                    exact_final_and_last_parameters=True,
                    controller_copied_from_actual_last_checkpoint=True,
                    extra_forward=0,
                    extra_backward=0,
                ),
                indent=2,
            )
            + "\n"
        )
    verified = verify_archives(root, meta, history, grads)
    for ref in meta["historical_checkpoints"]:
        assert digest(Path(ref["path"])) == ref["sha256"]
    bindings = []
    for r in trials:
        if r["BK_forward"]:
            b = r["coupling_binding"]
            assert b["evaluated_c2"] == b["adaptation_c2"]
            bindings.append(
                dict(
                    update=r["update"],
                    attempt=r["attempt"],
                    C2=b["evaluated_c2"],
                    exact_adaptation_binding=True,
                )
            )
    (root / "coupling_binding_verification.json").write_text(json.dumps(bindings, indent=2) + "\n")
    states = [status["initial_metrics"]] + [r["after"] for r in history]
    audit0 = load(root / "initial_audit.json")
    audits = [audit0] + [r["initial"] for r in history]
    iterations = list(range(58, 59 + len(history)))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), layout="constrained")
    axes[0].plot(iterations, [s["total_loss"] for s in states], "o-", label="BK combined")
    for key, label in [("positivity_loss", "Positivity"), ("monotonicity_loss", "Strict decrease")]:
        axes[1].plot(iterations, [s[key] for s in states], "o-", label=label)
    axes[1].plot(
        iterations,
        [s["total_loss"] - s["positivity_loss"] - s["monotonicity_loss"] for s in states],
        "o-",
        label="Ordering combined",
    )
    for key in ("0_2", "2_4", "0_4"):
        axes[2].plot(iterations, [s["ordering"][key]["loss"] for s in states], "o-", label=key)
    for ax in axes:
        ax.set_xlabel("Accepted checkpoint iteration")
        ax.grid(alpha=0.2)
        ax.legend()
    fig.savefig(root / "loss_convergence.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
    for ax, key, bound in zip(axes, ("original_loss", "NC", "charm"), (2.2999, 2.3, 3.0)):
        ax.plot(iterations, [a[key] for a in audits], "o-")
        ax.axhline(bound, ls="--", color="red")
        ax.set(xlabel="Accepted iteration", ylabel=key)
        ax.grid(alpha=0.2)
    fig.savefig(root / "fit_constraints.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
    axes[0].plot(
        iterations,
        [meta["initial_C2"]] + [r["coupling_binding"]["evaluated_c2"] for r in history],
        "o-",
    )
    axes[0].set_ylabel("C2")
    axes[1].plot(
        iterations[1:],
        [r.get("history_cycle_fraction", r.get("multiplier", 0)) for r in history],
        "o-",
    )
    axes[1].set_ylabel("History cycle fraction (0 = pure fallback)")
    axes[2].plot(
        iterations[1:], [r["actual_parameter_norm"] for r in history], "o-", label="Actual NN step"
    )
    axes[2].plot(
        iterations[1:],
        [r.get("correction_from_historical_norm", 0) for r in history],
        "o-",
        label="QP correction",
    )
    axes[2].legend()
    for ax in axes:
        ax.set_xlabel("Accepted iteration")
        ax.grid(alpha=0.2)
    fig.savefig(root / "joint_steps.png", dpi=160)
    plt.close(fig)
    high = status["high"]
    comparisons = [(100000, states[0], states[-1])]
    spectrum_pairs = [(100000, root / "start", Path(status["final_low_archive"]))]
    if high["executed"]:
        comparisons.append((500000, high["before"], high["after"]))
        spectrum_pairs.append((500000, Path(meta["source_high_archive"]), root / "final_500000"))
    for mc, before, after in spectrum_pairs:
        b = np.load(before / "full_spectra.npz")
        a = np.load(after / "full_spectra.npz")
        plot(root, b["spectrum"], a["spectrum"], b["k"], mc, "History final", "Iteration58")
        signed_zoom(root, b["spectrum"], a["spectrum"], b["k"], mc)
    peak = (
        max(
            [r.get("peak_gpu_bytes", 0) for r in trials]
            + [g["timing"]["peak_gpu_bytes"] for g in grads]
            + [0]
        )
        / 2**30
    )
    previous_path = Path(meta["source"]).parent / "status.json"
    previous = load(previous_path)
    previous_gain = previous["initial_metrics"]["total_loss"] - previous["spectral_loss"]
    current_gain = states[0]["total_loss"] - states[-1]["total_loss"]
    lines = [
        "# Phase4 历史联合方向外推（experimental）",
        "",
        f"从1956889、iteration58恢复，完成{len(history)}/{status['requested_updates']}次有效更新，最终iteration{status['iteration']}。",
        f"停止原因 `{status['stop']}`。若完成预算，不据此宣称收敛。",
        "",
        "历史方向使用48→53和53→58的完整网络及log(C2)增量，各除以2.5个两步循环后取平均，即(58−48)/5。"
        "基方向在本批固定。先尝试2倍，成功后升为3倍、4倍；失败依次减半，随后使用当前点真实BK梯度和原QP/廉价拟合恢复。"
        "sigma0使用原有[80,120]范围的廉价有界优化。",
        "",
        "QP在新C2下投影完整网络提案，检查NC、charm、总拟合Loss和全部原初态约束，必要时最多四次廉价重线性化。"
        "搜索内部总Loss余量1e-5，实际验收仍为2.2999。"
        "每个候选均由实际动态BK和既有逐项谱保护判据接受。",
        "",
        "FP64、15914网络参数、571径向节点、8002动量节点、MC100000/seed7、Ymax10、stage_cache和严格零伴随跳过。"
        "原Loss权重、静态校准、五快度正性/严格递减、[2,11]三组零margin排序、gamma及全部初态条件保持原定义。",
        "",
        f"BK联合Loss {states[0]['total_loss']:.12g}→{states[-1]['total_loss']:.12g}，"
        f"下降{current_gain / states[0]['total_loss']:.3%}。",
        f"原训练Loss {audit0['original_loss']:.12g}→{audits[-1]['original_loss']:.12g}；"
        f"NC={audits[-1]['NC']:.12g}，charm={audits[-1]['charm']:.12g}。",
        f"C2 {meta['initial_C2']:.16g}→{status['C2']:.16g}；sigma0={status['sigma0']:.16g}。",
        "",
        "|iteration|方式|倍数|C2|原训练Loss|NC|charm|BK联合|正性|严格递减|排序合计|实际下降|QP修正范数|",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in history:
        s = r["after"]
        order = s["total_loss"] - s["positivity_loss"] - s["monotonicity_loss"]
        lines.append(
            f"|{r['iteration']}|{r['kind']}|{r.get('multiplier', 0):g}|"
            f"{r['coupling_binding']['evaluated_c2']:.12g}|"
            f"{r['original_after']:.10g}|{r['initial']['NC']:.9g}|{r['initial']['charm']:.9g}|{s['total_loss']:.10g}|"
            f"{s['positivity_loss']:.8g}|{s['monotonicity_loss']:.8g}|{order:.8g}|{r['actual_decrease']:.8g}|"
            f"{r.get('correction_from_historical_norm', 0):.5g}|"
        )
    lines += [
        "",
        "|MC|Y|负谱前→后|floor前→后|回升前→后|平段前→后|严格递减违规前→后|",
        "|---:|---:|---|---|---|---|---|",
    ]
    for mc, b, a in comparisons:
        for i, y in enumerate((0, 2, 4, 6, 8, 10)):
            columns = [
                f"{b[k][i]}→{a[k][i]}"
                for k in (
                    "negative_count",
                    "floor_violations",
                    "rising_intervals",
                    "flat_intervals",
                    "strict_violations",
                )
            ]
            lines.append(f"|{mc}|{y}|" + "|".join(columns) + "|")
    lines += ["", "|MC|排序|Loss前→后|点数前→后|宽度前→后|", "|---:|---|---|---|---|"]
    for mc, b, a in comparisons:
        for key in ("0_2", "2_4", "0_4", "0_6", "0_8", "0_10"):
            u, v = b["ordering"][key], a["ordering"][key]
            lines.append(
                f"|{mc}|{key}|{u['loss']:.8g}→{v['loss']:.8g}|{u['violations']}→{v['violations']}|"
                f"{u['violation_width_logk']:.8g}→{v['violation_width_logk']:.8g}|"
            )
    lines += [
        "",
        f"真实候选forward {status['BK_candidate_forwards']}次，"
        f"回退梯度forward {status['gradient_forwards']}次，"
        f"native backward {status['native_backwards']}次，"
        f"最终500000复核{status['final_high_forwards']}次。",
        f"总耗时{status['total_seconds']:.3f}s，候选/梯度记录的峰值显存{peak:.3f}GiB。",
        f"最终高预算改善和保护判据通过={high['passed']}，原因={high.get('reasons', [])}。",
        f"前一批每分钟BK下降{previous_gain / (previous['total_seconds'] / 60):.7g}，本批每分钟下降"
        f"{current_gain / (status['total_seconds'] / 60):.7g}；"
        "不同起点和搜索路径，仅作实际耗时对照。",
        "",
        "拒绝与失败均保留在trials.json、update_*/extrapolate_*/cheap.json。",
    ]
    for r in trials:
        if r["reasons"]:
            lines.append(
                f"- update{r['update']}/candidate{r['attempt']}，{r['kind']}，"
                f"BK={r['BK_forward']}，{', '.join(r['reasons'])}"
            )
    lines += [
        "",
        "启动时曾因张量字典直接比较触发Python错误，已修复比较函数，原始失败保留于startup_failure_01；该失败无BK调用。",
        "第11步曾将QP修正限制为原提案的两倍，三个廉价方向因此被拒绝。"
        "该搜索控制比既有自适应信赖域更紧。三个动态回退候选未通过后，在完整候选写出时暂停，"
        "改为使用既有自适应信赖域与两倍提案尺度的较大值，未修改正式约束。"
        "管理性暂停、恢复、原始中断栈和两段执行代码完整保留于operator_pause_01.json、"
        "operator_interruption_01.txt、resume01.json及executed_*.py。"
        "若中断发生于单候选决策和聚合日志写出之间，归档时从完整决策文件补齐计数，详见aggregate_log_reconciliation.json。",
        "",
        "纯外推失败后的回退重建当前点图；组合模式在廉价参数修改前复用接受图。"
        "最终点无匹配梯度时明确保留为空，历史点梯度不重命名。",
        "iteration69处观察到互补响应，随后使用现有网络梯度QP方向加上0.75个历史循环方向，"
        "在新C2下再做相同QP和非线性审计。历史部分权重按1、0.5、0.25、0.1、2尝试。"
        "原Loss权重和实际逐项保护不变，组合模式每个新点只执行一次合并backward。"
        "第二次暂停在完整候选后进行，已有iteration69梯度继续复用，记录见operator_pause_02.json、"
        "operator_interruption_02.txt、resume02.json及executed_resume02_*.py。",
        "",
        f"完整checkpoint里程碑{len(list((root / 'checkpoints').glob('*.pt')))}份。"
        "CPU归档检查见checkpoint_verification.json；"
        "原网络、优化器档案、控制状态、N0、轨迹、谱、replay和数值定义完整保存。",
        "",
        "仍存在谱违规时仅记为部分恢复。历史严格梯度acceptance_gate仍未通过；所有更新标记experimental。"
        "原训练Loss来自冻结DIS模型，本轮未计算真实HERA chi2。",
        "",
        "恢复命令使用同一模型配置及checkpoint，新的实验输出需为空目录。",
        "",
        "```bash",
        "PYTHONPATH=src:.testdeps:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \\",
        "TORCH_CUDA_ARCH_LIST=12.0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \\",
        "/home/a/xie/nlo-bk/nlo_bk_cluster_clean/.venv/bin/python -u \\",
        " scripts/phase4_history_extrapolation.py \\",
        f" --checkpoint {meta['source']} \\",
        f" --history48 {meta['historical_checkpoints'][0]['path']} \\",
        f" --history53 {meta['historical_checkpoints'][1]['path']} \\",
        f" --output {root} --updates {status['requested_updates']}",
        "```",
        "",
        "本批实际分三段执行，首次使用executed_phase4_history_extrapolation.py快照。"
        "第一次恢复为相同命令加--resume，对应executed_resume01_*.py及iteration68。"
        "第二次恢复为相同命令加--resume --gradient-correction，"
        "对应executed_resume02_*.py及iteration69。"
        "恢复命令依赖当时的完整last.pt及梯度记录，不能直接在已完成目录重复执行。"
        "当前源码含搜索余量修正和恢复支持，完整执行历史以三个快照及两个暂停记录为准。",
        "",
    ]
    (root / "RUN_REPORT.md").write_text("\n".join(lines))
    target = Path(__file__).resolve().parents[1] / "results" / root.name
    target.mkdir(parents=True, exist_ok=True)
    for f in root.rglob("*"):
        if f.is_file() and f.suffix in {".json", ".npz", ".png", ".log", ".txt", ".md", ".py"}:
            dest = target / f.relative_to(root)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest)
    manifest = {
        str(f.relative_to(root)): dict(
            sha256=digest(f),
            bytes=f.stat().st_size,
            locally_preserved=True,
            portable=f.suffix in {".json", ".npz", ".png", ".log", ".txt", ".md", ".py"},
        )
        for f in root.rglob("*")
        if f.is_file() and f.name not in {"artifact_manifest.json", "run.lock"}
    }
    (target / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("REPORTED", target, len(verified), "checkpoints", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    report(parser.parse_args().output)
