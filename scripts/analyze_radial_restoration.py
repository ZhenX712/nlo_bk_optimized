"""CPU-only radial attribution of the saved true-BK constrained updates.

G_i = dL/dN_i is a discrete gradient. Its nodal contributions G_i * delta_N_i
are summed directly: no extra dr, dlogr or radial measure belongs here.
No solver, CUDA kernel, initial state or acceptance threshold is changed.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import make_interp_spline

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "results/constrained_gradient_optimization"
START = "<!-- RADIAL_ATTRIBUTION_START -->"
END = "<!-- RADIAL_ATTRIBUTION_END -->"


def stable_delta_gamma(r, before, after, points=None):
    """Same quintic log-N derivative, applied to log(N_after/N_before).

    Computing the small log ratio with log1p avoids subtracting two large
    log-N fields and their nearly equal independently solved derivatives.
    """
    delta_log = np.log1p((after - before) / before)
    spline = make_interp_spline(np.log(r), delta_log, k=5)
    return 0.5 * spline(np.log(r if points is None else points), 1)


def partition_statistics(contribution, masks):
    total_absolute = float(np.abs(contribution).sum())
    if total_absolute == 0:
        raise ValueError("Zero contribution: no radial descent attribution can be asserted")
    coverage = np.stack(list(masks.values())).sum(axis=0)
    if not np.array_equal(coverage, np.ones_like(coverage)):
        raise ValueError("Radial partition has overlapping or missing native nodes")
    rows = []
    for label, mask in masks.items():
        values = contribution[mask]
        rows.append(
            dict(
                region=label,
                nodes=int(mask.sum()),
                predicted_loss_change=float(values.sum()),
                favorable_decrease=float(-values[values < 0].sum()),
                adverse_increase=float(values[values > 0].sum()),
                absolute_contribution=float(np.abs(values).sum()),
                absolute_fraction=float(np.abs(values).sum() / total_absolute),
            )
        )
    np.testing.assert_allclose(
        sum(row["predicted_loss_change"] for row in rows),
        contribution.sum(),
        rtol=1e-13,
        atol=1e-18,
    )
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def thresholds(r, original):
    return np.exp(np.interp([0.1, 0.5, 0.9], original, np.log(r)))


def shade(axes, r, borders):
    for ax in np.atleast_1d(axes).flat:
        ax.set_xscale("log")
        ax.set_xlim(r[0], r[-1])
        for low, high, color in (
            (r[0], borders[0], "#e3f1fc"),
            (borders[0], borders[2], "#fff1d3"),
            (borders[2], r[-1], "#eeeeee"),
        ):
            ax.axvspan(low, high, color=color, alpha=0.65, zorder=0)
        for border in borders:
            ax.axvline(border, color=".4", linewidth=0.65, linestyle=":")
        ax.grid(axis="x", which="major", alpha=0.2)


def five_panels(r, cases, borders, destination, name, zoom=None):
    fig, axes = plt.subplots(
        5, len(cases), figsize=(8 if len(cases) == 1 else 16, 11), sharex=True, squeeze=False
    )
    labels = [
        r"$N_{\rm before}(r)$",
        r"$-G(r)=-\partial\mathcal{L}/\partial N_0$",
        r"$\delta N_0(r)$",
        r"$\gamma_{\rm after}-\gamma_{\rm before}$",
        r"$G(r)\,\delta N_0(r)$ (per node)",
    ]
    for column, case in enumerate(cases):
        data = [
            case["before"],
            -case["gradient"],
            case["delta"],
            case["delta_gamma"],
            case["contribution"],
        ]
        for row, values in enumerate(data):
            ax = axes[row, column]
            ax.plot(r, values, color=f"C{column}", linewidth=1.15)
            if row == 0:
                ax.set_yscale("log")
                ax.set_ylim(3e-13, 1.5)
            else:
                ax.axhline(0, color="k", linewidth=0.6)
                ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3), useMathText=True)
            if column == 0:
                ax.set_ylabel(labels[row])
        axes[0, column].set_title(case["label"])
        axes[-1, column].set_xlabel(r"$r\ [\mathrm{GeV}^{-1}]$ (log scale)")
    shade(axes, r, borders)
    if len(cases) > 1:
        for row in range(1, 5):
            limit = max(float(np.abs(ax.lines[0].get_ydata()).max()) for ax in axes[row])
            for ax in axes[row]:
                ax.set_ylim(-1.08 * limit, 1.08 * limit)
    if zoom:
        window = (r >= zoom[0]) & (r <= zoom[1])
        for row in range(5):
            values = np.concatenate([ax.lines[0].get_ydata()[window] for ax in axes[row]])
            for ax in axes[row]:
                ax.set_xlim(*zoom)
                if row == 0:
                    ax.set_ylim(float(values.min()) / 1.3, float(values.max()) * 1.3)
                else:
                    limit = float(np.abs(values).max())
                    ax.set_ylim(-1.08 * limit, 1.08 * limit)
    fig.suptitle(
        "True BK negative-spectrum loss: saved FP64 radial response\n"
        "Shading fixed by ORIGINAL N0: blue <0.1; yellow 0.1–0.9; gray >=0.9",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for extension in ("png", "pdf"):
        fig.savefig(destination / f"{name}.{extension}", dpi=180)
    plt.close(fig)


def analyze(output, destination=None):
    output = Path(output)
    destination = Path(destination) if destination else output / "radial_attribution"
    destination.mkdir(parents=True, exist_ok=True)
    history = json.loads((output / "restoration.json").read_text())
    baseline_path = output / "analysis_mc100000/portable_gradients_and_state.npz"
    baseline = np.load(baseline_path)
    r, original, g0 = baseline["r"], baseline["N0"], baseline["positive_all_y_N0"]
    fixed = ~baseline["active"]
    before = original.copy()
    steps = []
    source_files = [baseline_path, output / "restoration.json"]
    for record in history["iterations"]:
        trial = next((t for t in record["trials"] if t.get("accepted")), None)
        if trial is None:
            continue
        index = record["iteration"]
        source = output / f"update_{index:02d}/accepted_portable.npz"
        accepted = np.load(source)
        after = accepted["N0"]
        gradient = accepted["gradient_N0"]
        np.testing.assert_array_equal(r, accepted["r"])
        if index == 0:
            expected = g0
        else:
            before_path = output / f"update_{index:02d}/before/portable_state.npz"
            saved_before = np.load(before_path)
            np.testing.assert_array_equal(before, saved_before["N0"])
            expected = saved_before["gradient_N0"]
            source_files.append(before_path)
        np.testing.assert_array_equal(gradient, expected)
        assert all(
            x.dtype == np.float64 and np.isfinite(x).all() for x in (r, before, after, gradient)
        )
        np.testing.assert_array_equal(before[fixed], after[fixed])
        delta = after - before
        contribution = gradient * delta
        np.testing.assert_allclose(
            contribution.sum(), -trial["predicted_amplitude_decrease"], rtol=1e-12, atol=1e-17
        )
        steps.append(
            dict(
                name=f"step_{index + 1:02d}",
                label=f"Update {index + 1}",
                before=before.copy(),
                after=after,
                gradient=gradient,
                delta=delta,
                delta_gamma=stable_delta_gamma(r, before, after),
                contribution=contribution,
                actual_loss_change=record["after"]["focused"] - record["before"]["focused"],
                recorded_prediction_error=float(
                    contribution.sum() + trial["predicted_amplitude_decrease"]
                ),
            )
        )
        before = after
        source_files.append(source)
    if not steps:
        raise ValueError("No accepted real-BK update exists")
    total = dict(
        name="original_to_final",
        label=f"Original → after {len(steps)} accepted updates",
        before=original,
        after=before,
        gradient=g0,
        delta=before - original,
        delta_gamma=stable_delta_gamma(r, original, before),
        contribution=g0 * (before - original),
        actual_loss_change=history["iterations"][len(steps) - 1]["after"]["focused"]
        - history["iterations"][0]["before"]["focused"],
    )
    cases = [total] + steps
    borders = thresholds(r, original)
    masks_N = {
        "dilute_N0_lt_0.1": original < 0.1,
        "transition_N0_0.1_to_0.9": (original >= 0.1) & (original < 0.9),
        "saturated_N0_ge_0.9": original >= 0.9,
    }
    masks_r = {"r_lt_1": r < 1, "r_1_to_10": (r >= 1) & (r < 10), "r_ge_10": r >= 10}
    summaries = {}
    radial = []
    regions = []
    for case in cases:
        c = case["contribution"]
        absolute = np.abs(c)
        cdf = absolute.cumsum() / absolute.sum()
        q_indices = np.searchsorted(cdf, [0.05, 0.25, 0.5, 0.75, 0.95])
        q_interp = np.exp(np.interp([0.05, 0.25, 0.5, 0.75, 0.95], cdf, np.log(r)))
        direct_gamma = 0.5 * (
            make_interp_spline(np.log(r), np.log(case["after"]), k=5)(np.log(r), 1)
            - make_interp_spline(np.log(r), np.log(case["before"]), k=5)(np.log(r), 1)
        )
        discrepancy = float(np.max(np.abs(case["delta_gamma"] - direct_gamma)))
        assert discrepancy < 3e-12, (
            "Stable gamma difference disagrees with independent formal derivative subtraction"
        )
        item = dict(
            label=case["label"],
            predicted_loss_change=float(c.sum()),
            actual_loss_change=case["actual_loss_change"],
            local_prediction_residual=float(case["actual_loss_change"] - c.sum()),
            relative_prediction_residual=float(
                abs(case["actual_loss_change"] - c.sum()) / abs(case["actual_loss_change"])
            )
            if case["actual_loss_change"]
            else None,
            absolute_contribution=float(absolute.sum()),
            favorable_decrease=float(-c[c < 0].sum()),
            adverse_increase=float(c[c > 0].sum()),
            raw_gradient_peak_r=float(r[np.abs(case["gradient"]).argmax()]),
            delta_N0_peak_r=float(r[np.abs(case["delta"]).argmax()]),
            contribution_peak_r=float(r[absolute.argmax()]),
            delta_gamma_peak_r=float(r[np.abs(case["delta_gamma"]).argmax()]),
            central_90_absolute_nodal_r=[float(r[q_indices[0]]), float(r[q_indices[-1]])],
            central_90_absolute_nodal_N0=[
                float(original[q_indices[0]]),
                float(original[q_indices[-1]]),
            ],
            central_90_covered_fraction=float(
                absolute[q_indices[0] : q_indices[-1] + 1].sum() / absolute.sum()
            ),
            interpolated_absolute_quantile_r=q_interp.tolist(),
            gamma_difference_consistency_max_abs=discrepancy,
        )
        for scheme, masks in (("original_N0", masks_N), ("fixed_r", masks_r)):
            stats = partition_statistics(c, masks)
            item[scheme] = stats
            regions.extend(dict(case=case["name"], scheme=scheme, **row) for row in stats)
        summaries[case["name"]] = item
        for i, rr in enumerate(r):
            radial.append(
                dict(
                    case=case["name"],
                    r=float(rr),
                    N0_original=float(original[i]),
                    N0_before=float(case["before"][i]),
                    N0_after=float(case["after"][i]),
                    negative_gradient=float(-case["gradient"][i]),
                    delta_N0=float(case["delta"][i]),
                    delta_gamma=float(case["delta_gamma"][i]),
                    G_delta_N0=float(c[i]),
                    cumulative_predicted_change=float(c[: i + 1].sum()),
                    cumulative_absolute_fraction=float(cdf[i]),
                    fixed_initial_node=bool(fixed[i]),
                )
            )
    step_sum = np.stack([s["contribution"] for s in steps]).sum(axis=0)
    np.testing.assert_allclose(sum(s["delta"] for s in steps), total["delta"], atol=0, rtol=0)
    summary = dict(
        experimental=True,
        source_experiment_status=history["status"],
        MC=100000,
        seed=7,
        C2=history["C2"],
        radial_nodes=len(r),
        momentum_nodes=len(baseline["k"]),
        Ymax=float(baseline["y"][-1]),
        definition="G_i=dL/dN_i of the discrete full-rapidity negative-spectrum focused objective; sum G_i*delta_N_i without extra integration weights",
        region_definition="Both partitions are diagnostics, not new formal cuts. All amplitude boundaries are fixed by ORIGINAL N0 for comparison.",
        N0_threshold_r=dict(zip(("N0_0.1", "N0_0.5", "N0_0.9"), borders.tolist())),
        cases=summaries,
        stepwise_prediction_sum=float(step_sum.sum()),
        initial_gradient_total_prediction=float(total["contribution"].sum()),
        actual_total_loss_change=total["actual_loss_change"],
        scope="Local feasible-update attribution at the archived initial state and objective. It is conditional on logits metric/trust region/active constraints, not a causal proof of the origin of the negative spectrum.",
        source_sha256={
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in source_files
        },
    )
    (destination / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    write_csv(destination / "nodal_contributions.csv", radial)
    write_csv(destination / "regional_contributions.csv", regions)
    np.savez_compressed(
        destination / "radial_fields.npz",
        r=r,
        original=original,
        stepwise_G_delta_N0=step_sum,
        **{
            f"{case['name']}_{field}": case[field]
            for case in cases
            for field in ("before", "after", "gradient", "delta", "delta_gamma", "contribution")
        },
    )
    five_panels(r, [total], borders, destination, "five_radial_fields")
    five_panels(r, steps, borders, destination, "five_radial_fields_by_update")
    five_panels(r, [total], borders, destination, "five_radial_fields_zoom", zoom=(0.5, 8.0))
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for case in cases:
        c = case["contribution"]
        axes[0].plot(r, np.cumsum(c), label=case["label"])
        axes[1].plot(r, np.cumsum(abs(c)) / sum(abs(c)), label=case["label"])
    shade(axes, r, borders)
    axes[0].set_ylabel("Cumulative predicted loss change")
    axes[0].legend(fontsize=8)
    axes[1].set_ylabel("Cumulative absolute contribution")
    axes[1].set_xlabel(r"$r\ [\mathrm{GeV}^{-1}]$")
    axes[1].axhline(0.05, color=".4", ls="--", lw=0.6)
    axes[1].axhline(0.95, color=".4", ls="--", lw=0.6)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(destination / f"cumulative_radial_contributions.{ext}", dpi=180)
    plt.close(fig)
    write_report(output, destination, summary)
    print(json.dumps(summary["cases"]["original_to_final"], indent=2))
    return summary


def write_report(output, destination, summary):
    item = summary["cases"]["original_to_final"]
    q = item["central_90_absolute_nodal_r"]
    threshold = summary["N0_threshold_r"]
    prefix = destination.relative_to(ROOT).as_posix()
    lines = [
        "# 真实 BK 受约束更新的径向贡献（experimental）",
        "",
        "本诊断复用已有 MC=100000、seed=7、固定 C²=0.77971565338098747、Ymax=2 的真实 BK 梯度和三次接受更新；原生 571 个 r 节点、8002 个 k 节点。没有重新演化、重新训练或修改物理/验收定义。",
        "",
        f"**主要结论：已接受更新的线性预测贡献集中在 r≈{q[0]:.3f}–{q[1]:.3f} GeV⁻¹，覆盖 {100 * item['central_90_covered_fraction']:.3f}% 的贡献绝对值。对应原始 N0≈{item['central_90_absolute_nodal_N0'][0]:.5f}–{item['central_90_absolute_nodal_N0'][1]:.5f}，属于稀薄端至过渡区起点；不是极小 r 或深饱和尾部。**",
        "",
        f"原始 |G| 峰值在 r={item['raw_gradient_peak_r']:.8g}，实际 |G δN0| 峰值在 r={item['contribution_peak_r']:.8g}，|δN0| 峰值在 r={item['delta_N0_peak_r']:.8g}。梯度大并不意味着满足约束的更新也能在该处取得较大下降；当前更新还受到独立 logits 的度量、trust region 和初态约束影响。",
        "",
        f"![五个径向量，共享对数径向轴]({prefix}/five_radial_fields.png)",
        "",
        "五联图保留各量的单位和正负号，只有横轴共享。第一幅使用原始 N0、原始梯度 G0、最终相对原始的总变化 ΔN0；各步图则严格配对该步 before 梯度与该步 δN0。第 5 行是每个离散节点的预测 Loss 变化，负值表示下降，正值表示抵消。",
        "",
        r"离散链式法则为 $\delta\mathcal L_{\rm pred}=\sum_i G_i\,\delta N_i$。G 已含真实 BK 和 Filon 离散化的积分权重，不能再乘 dr、dlog r 或额外径向测度。",
        "",
        r"γ 定义沿用五次 log-N 样条的 $\frac12 d\log N/d\log r$。Δγ 用同一样条对 log1p(δN/N_before) 求导，避免两个近等导数相减的 FP64 消减；与直接求 γ_after−γ_before 的最大差异逐案保存在 summary.json。",
        "",
        f"原始梯度对最终总变化的预测 ΔLoss={item['predicted_loss_change']:.12g}；实际动态 ΔLoss={item['actual_loss_change']:.12g}，两者相差实际下降量的 {100 * item['relative_prediction_residual']:.3f}%。逐步使用各步真实梯度所得预测之和={summary['stepwise_prediction_sum']:.12g}。两种预测的差异含梯度沿途变化，实际与局部预测的差异还含有限步长曲率和动态积分配置变化，不能自动当作解析 backward 残差。",
        "",
        "## 径向分区",
        "",
        f"背景按原始 N0 固定：N0<0.1 为 r<{threshold['N0_0.1']:.6g}；0.1≤N0<0.9 为 {threshold['N0_0.1']:.6g}≤r<{threshold['N0_0.9']:.6g}；N0≥0.9 为 r≥{threshold['N0_0.9']:.6g}。N0=0.5 对应 r={threshold['N0_0.5']:.6g}。这些只是解释性分区，不是新增物理 cut 或正式阈值。",
        "",
        "| 分区 | 预测 ΔLoss | 有利下降量 | 抵消量 | 贡献绝对值占比 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    names = {
        "dilute_N0_lt_0.1": "N0<0.1",
        "transition_N0_0.1_to_0.9": "0.1≤N0<0.9",
        "saturated_N0_ge_0.9": "N0≥0.9",
        "r_lt_1": "r<1",
        "r_1_to_10": "1≤r<10",
        "r_ge_10": "r≥10",
    }
    for scheme in ("original_N0", "fixed_r"):
        for row in item[scheme]:
            lines.append(
                f"| {names[row['region']]} | {row['predicted_loss_change']:.9g} | {row['favorable_decrease']:.9g} | {row['adverse_increase']:.9g} | {100 * row['absolute_fraction']:.6f}% |"
            )
    lines.extend(
        [
            "",
            "占比按 |G δN| 归一化，避免正负抵消导致百分比误读。5%–95% 窗口给出原生网格节点的精确端点；summary.json 另存 log-r 插值得到的分位半径。",
            "",
            f"![逐步五联图]({prefix}/five_radial_fields_by_update.png)",
            "",
            f"![主要贡献区域放大]({prefix}/five_radial_fields_zoom.png)",
            "",
            f"![累计贡献]({prefix}/cumulative_radial_contributions.png)",
            "",
            "## 解释范围",
            "",
            "这些数据支持“当前真实高预算负谱目标的受约束下降，主要通过 r≈1–4 的稀薄侧至过渡起点形状变化实现”。原始梯度峰值表明极小 r 对独立绝对 N0 扰动有较大局部灵敏度；当前允许更新在该区域非常小。两者不矛盾。",
            "",
            "本诊断不能单独证明负谱产生的全局因果来源，也不能把未变化的饱和区称为没有物理影响。真实 BK 与傅里叶变换均有跨半径耦合；贡献依赖当前初态、Loss、坐标度量与约束。逐区域干预还需要独立的初态物理验收和动态 BK 检查，本次未追加此类实验。",
            "",
            "原有完整谱验收仍失败，acceptance_gate 不变。本次只有读取记录和 CPU 数值分析。",
            "",
            "复现：`PYTHONPATH=src python scripts/analyze_radial_restoration.py`。完整 FP64 逐节点/分区 CSV、数组 NPZ、PNG/PDF 和来源 SHA256 保存在同目录。",
        ]
    )
    (ROOT / "RADIAL_ATTRIBUTION.md").write_text("\n".join(lines) + "\n")
    section = (
        "\n".join(
            [
                START,
                "## 受约束更新的径向贡献",
                "",
                f"原始至最终更新的 |G δN0| 中，{100 * item['central_90_covered_fraction']:.3f}% 集中在原生节点 r={q[0]:.3f}–{q[1]:.3f} GeV⁻¹；贡献峰值 r={item['contribution_peak_r']:.5g}，原始 |G| 峰值 r={item['raw_gradient_peak_r']:.5g}。因此当前可行下降主要由稀薄侧到过渡起点的形状变化实现，不能仅依据原始梯度峰值判定控制区域。",
                "",
                f"![共享对数径向轴的五联图]({prefix}/five_radial_fields.png)",
                "",
                "[完整径向分析与分区表](RADIAL_ATTRIBUTION.md)。这是当前更新的局部贡献诊断，不是负谱起因的因果证明；完整谱物理验收状态不变。",
                END,
            ]
        )
        + "\n"
    )
    (destination / "report_section.md").write_text(section)
    target = ROOT / "CONSTRAINED_OPTIMIZATION.md"
    if target.exists():
        current = target.read_text()
        if START in current:
            first = current.index(START)
            last = current.index(END, first) + len(END)
            current = current[:first] + section.rstrip() + current[last:]
        else:
            current = current.rstrip() + "\n\n" + section
        target.write_text(current)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(DEFAULT))
    parser.add_argument("--destination")
    args = parser.parse_args()
    analyze(args.output, args.destination)
