"""CPU-only reporting and archive verification for the rolling Phase4 run."""

import argparse
import csv
import time
import traceback
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from phase4_rolling_history import OUT, START, checked_binding, ex, load, old, read, run
from report_phase4_joint_scalars import plot


def flat_metrics(m):
    result = dict(
        BK=m["total_loss"],
        positivity=m["positivity_loss"],
        strict=m["monotonicity_loss"],
        calibrated_ordering=m["total_loss"] - m["positivity_loss"] - m["monotonicity_loss"],
    )
    for i, y in enumerate(m["y"]):
        for key in (
            "minimum",
            "negative_count",
            "floor_violations",
            "rising_intervals",
            "flat_intervals",
            "strict_violations",
            "positivity_max",
            "monotonicity_max",
            "per_positivity",
            "per_monotonicity",
        ):
            result[f"Y{y:g}_{key}"] = m[key][i]
    for key, order in m["ordering"].items():
        for name in (
            "loss",
            "focused_loss",
            "violations",
            "maximum_violation",
            "violation_width_logk",
        ):
            result[f"order_{key}_{name}"] = order[name]
    return result


def curve(root, rows):
    x = [r["iteration"] for r in rows]
    fig, axs = plt.subplots(2, 3, figsize=(16, 8), layout="constrained")
    for ax, keys, labels, title in [
        (
            axs[0, 0],
            ["BK", "positivity", "strict", "calibrated_ordering"],
            ["Combined", "Positivity", "Strict decrease", "Ordering"],
            "Fixed calibration",
        ),
        (
            axs[0, 1],
            [f"order_{k}_loss" for k in ("0_2", "2_4", "0_4")],
            ["0 → 2", "2 → 4", "0 → 4"],
            "Raw ordering penalties",
        ),
        (axs[0, 2], ["Y8_minimum", "Y10_minimum"], ["Y=8", "Y=10"], "Spectral minima"),
        (
            axs[1, 0],
            ["Y8_negative_count", "Y10_negative_count", "order_0_2_violations"],
            ["Y=8 negative", "Y=10 negative", "0 → 2 order"],
            "Violation counts",
        ),
    ]:
        for key, label in zip(keys, labels, strict=True):
            ax.plot(x, [r[key] for r in rows], ".-", label=label)
        ax.set_title(title)
        ax.legend()
    ax = axs[1, 1]
    for key, cap in [("original", 2.2999), ("NC", 2.3), ("charm", 3.0)]:
        ax.plot(x, [cap - r[key] for r in rows], ".-", label=key)
    ax.set_yscale("symlog", linthresh=1e-6)
    ax.set_title("Distance to fit limits")
    ax.legend()
    ax = axs[1, 2]
    ax.plot(x, [r["C2"] for r in rows], ".-", color="tab:blue")
    ax.set_ylabel("C2", color="tab:blue")
    twin = ax.twinx()
    twin.plot(x, [r["sigma0"] for r in rows], ".-", color="tab:orange")
    twin.set_ylabel("sigma0", color="tab:orange")
    ax.set_title("Scalar parameters")
    for ax in axs.flat:
        ax.set_xlabel("Accepted iteration")
        ax.grid(alpha=0.25)
    fig.savefig(root / "loss_convergence.png", dpi=170)
    plt.close(fig)


def verify(root, src, history, trials, gradients, status):
    assert len(history) == status["accepted_updates"]
    assert len(gradients) == status["native_backwards"]
    assert len({g["iteration"] for g in gradients}) == len(gradients)
    assert len([r for r in trials if r["BK_forward"]]) == status["candidate_forwards"]
    assert [r["path"] for r in history] == [r["path"] for r in trials if r["accepted"]]
    m = src["metrics"]
    for i, row in enumerate(history, 1):
        assert row["iteration"] == START + i and row["before"] == m
        assert not run.rejection(m, row["after"], row["initial"])
        assert row["initial"]["NC"] <= 2.3 and row["initial"]["charm"] <= 3.0
        assert row["initial"]["original_loss"] <= 2.2999
        folder = Path(row["path"])
        log_c2 = load(folder / "projection/provisional.pt")["joint_state"]["log_c2"]
        binding = checked_binding(row["coupling_binding"], log_c2, row["C2"])
        assert read(folder / "replay.json")["adaptation_c2"] == binding["adaptation_c2"]
        assert (
            row["history_iterations"]
            == list(range(START + i - row["window_length"] - 1, START + i))
            or not row["window_length"]
        )
        m = row["after"]
    path = root / ("final.pt" if status["high_pass"] else "failed_high_budget_candidate.pt")
    files = [*sorted((root / "checkpoints").glob("iteration_*.pt")), path]
    assert len(files) == 1 + len(history) // 5
    verified = []
    for file in files:
        point = load(file)
        i = point["iteration"]
        assert point["metrics"] == (
            history[i - START - 1]["after"] if i > START else src["metrics"]
        )
        assert ex.identical(point["original_optimizers"], src["original_optimizers"])
        assert ex.identical(point["original_feasible_lbfgs"], src["original_feasible_lbfgs"])
        assert ex.identical(point["calibration"], src["calibration"])
        assert point["config"] == src["config"]
        assert [n for n, _ in point["rolling_window"]] == list(range(i - 5, i + 1))
        assert point["rolling_window"][-1][1].numel() == 15916
        assert point["spectra"].shape == (6, 8002) and point["N0"].shape == (571,)
        with np.load(Path(point["primary_archive"]) / "state.npz") as a:
            for f, k in [("trajectory_N", "NrY"), ("N0", "N0"), ("spectra", "spectrum")]:
                assert point[f].dtype == torch.float64 and np.array_equal(point[f].numpy(), a[k])
        assert Path(point["primary_replay_path"]).is_file()
        verified.append(dict(checkpoint=str(file), iteration=i, sha256=old.sha(file)))
    old.write(root / "checkpoint_verification.json", verified)


def report(root):
    status = read(root / "status.json")
    meta = read(root / "input_provenance.json")
    assert status["status"] == "complete_experimental"
    assert old.sha(root / "source_iteration79.pt") == meta["sha256"]
    src = load(root / "source_iteration79.pt")
    history, trials, grads = [
        read(root / (k + ".json")) for k in ("history", "trials", "gradients")
    ]
    high = read(root / "high_budget_validation.json")
    verify(root, src, history, trials, grads, status)
    final = load(root / "last.pt") if history else src
    checked_binding(high["coupling_binding"], final["joint_state"]["log_c2"], final["C2"])
    before = src["metrics"]
    last = history[-1]["after"] if history else before
    rows = []
    for row in [None, *history]:
        a = row["initial"] if row else src["original_initial_audit"]
        r = row or {}
        rows.append(
            dict(
                iteration=r.get("iteration", START),
                family=r.get("family", "start"),
                multiplier=r.get("multiplier"),
                window_length=r.get("window_length"),
                seconds=r.get("step_seconds"),
                original=a["original_loss"],
                NC=a["NC"],
                charm=a["charm"],
                C2=r.get("C2", src["C2"]),
                sigma0=r.get("sigma0", src["sigma0"]),
                **flat_metrics(r.get("after", before)),
            )
        )
    with (root / "accepted.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    curve(root, rows)
    for mc, start, end, base in [
        (100000, root / "start", Path(status["final_primary_archive"]), 79),
        (500000, Path(high["reference"]), root / "final_500000", 78),
    ]:
        with np.load(start / "full_spectra.npz") as b, np.load(end / "full_spectra.npz") as a:
            assert np.array_equal(b["k"], a["k"])
            plot(
                root,
                b["spectrum"],
                a["spectrum"],
                a["k"],
                mc,
                f"Iteration {status['iteration']}",
                f"Iteration {base}",
            )
    final = rows[-1]
    lines = [
        "# Phase4 滚动外推与真实梯度修正（实验）",
        "",
        f"从 iteration79 的完整参数开始，完成 {len(history)}/{status['requested']} 次有效更新，"
        f"终点 iteration{status['iteration']}。停止原因 `{status['stop']}`。",
        f"主预算联合 Loss {before['total_loss']:.10g} → {last['total_loss']:.10g}，"
        f"下降 {1 - last['total_loss'] / before['total_loss']:.3%}。",
        f"500000 点复核使用已验收的 iteration78 对照。iteration79 只有主预算结果。"
        f"高预算 Loss {high['before']['total_loss']:.10g} → {high['after']['total_loss']:.10g}，"
        f"改善及逐项保护判据通过={high['passed']}，拒绝原因 {high['reasons']}。",
        f"最终 C2={final['C2']:.16g}，sigma0={final['sigma0']:.16g}，"
        f"冻结 DIS 模型拟合 Loss={final['original']:.12g}，"
        f"NC={final['NC']:.12g}，charm={final['charm']:.12g}。",
        "",
        "每步只更新已接受记录。历史提案使用最近五次网络和两标量对数增量的均值，"
        "缩步或梯度修正后从短窗口重新积累。sigma0 在原有界优化中复核。"
        "真实 BK 梯度只针对当前网络和固定 C2。全部实际决策使用原逐项验收与拟合保护。",
        "该实验不改变历史严格梯度验收状态。尚有违规时只计部分恢复。",
        "",
        "|搜索方式与倍率|提案|真实 forward|接受|接受/提案|接受/forward|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, v in status["by_strategy"].items():
        rate = v["rate_per_forward"]
        text = "—" if rate is None else f"{rate:.1%}"
        lines.append(
            f"|{key}|{v['attempts']}|{v['forward']}|{v['accepted']}|"
            f"{v['rate_per_trial']:.1%}|{text}|"
        )
    effective = status["seconds_per_update"]
    lines.extend(
        [
            "",
            f"候选 forward {status['candidate_forwards']} 次，额外梯度 forward "
            f"{status['gradient_forwards']} 次，合并 backward {len(grads)} 次，"
            "最终高预算 forward 1 次。",
            f"训练耗时 {status['elapsed_training_s']:.2f} 秒，平均每次有效更新 "
            f"{round(effective, 2) if effective else '—'} 秒，含拒绝和回退。"
            f"每分钟降低 {status['loss_decrease_per_minute']:.7g}。"
            f"计入高预算后总耗时 {status['total_seconds']:.2f} 秒，"
            f"每分钟降低 {status['loss_decrease_per_minute_including_high']:.7g}。",
            "",
            "|MC|Y|最小谱值|负谱|floor|回升|平段|严格递减违规|",
            "|---:|---:|---|---|---|---|---|---|",
        ]
    )
    pairs = [(100000, before, last), (500000, high["before"], high["after"])]
    for mc, b, a in pairs:
        for i, y in enumerate(run.Y):
            counts = [
                f"{b[k][i]}→{a[k][i]}"
                for k in (
                    "negative_count",
                    "floor_violations",
                    "rising_intervals",
                    "flat_intervals",
                    "strict_violations",
                )
            ]
            lines.append(
                f"|{mc}|{y:g}|{b['minimum'][i]:.6g}→{a['minimum'][i]:.6g}|" + "|".join(counts) + "|"
            )
    lines += ["", "|MC|排序|违规点|原始分项 Loss|", "|---:|---|---|---|"]
    for mc, b, a in pairs:
        for key, v in a["ordering"].items():
            u = b["ordering"][key]
            lines.append(
                f"|{mc}|{key}|{u['violations']}→{v['violations']}|{u['loss']:.7g}→{v['loss']:.7g}|"
            )
    lines += [
        "",
        "逐次记录见 [accepted.csv](accepted.csv)，投影、拒绝及失败见 trials.json。",
        "",
        "![Loss](loss_convergence.png)",
        "",
        "![主预算](full_spectra_100000.png)",
        "",
        "![高预算](full_spectra_500000.png)",
        "",
    ]
    if status["stop"] != "budget_reached":
        lines.append("## 最后一个搜索点的拒绝条件")
        for r in trials:
            if r["iteration"] > status["iteration"]:
                lines.append(f"- {r['family']} × {r['multiplier']:g}，" + ", ".join(r["reasons"]))
    (root / "RUN_REPORT.md").write_text("\n".join(lines) + "\n")
    old.write(root / "report_status.json", dict(completed=True, at=time.time()))
    print("REPORT_READY", root / "RUN_REPORT.md", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    root = parser.parse_args().output
    try:
        report(root)
    except BaseException:
        (root / "report_failure.txt").write_text(traceback.format_exc())
        raise
