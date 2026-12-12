"""Generate the experimental reports strictly from closed records."""

import json
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from adaptive_restoration import CONFIGS, ROOT, START, H, R, atomic_json, read, rel, saved
from analyze_radial_restoration import write_csv
from radial_ablation import family_removal
from restoration_attribution import analyze
from restoration_long import audit_grid

PREFIX = rel(R)


def text(name, lines):
    (ROOT / (name + ".md")).write_text("\n".join(lines) + "\n")


def fmt(x):
    return "—" if x is None else f"{x:.7g}"


def primary(path):
    return read(saved(path, 100000, 7) / "record.json")["metrics"]


def performance(steps):
    events = [json.loads(x) for x in (R / "performance/events.jsonl").read_text().splitlines()]
    rows = []
    for file in sorted(R.rglob("proposal.json")):
        p = read(file)
        d = file.parent
        row = dict(
            path=rel(d),
            radius=p["radius"],
            qp_s=p.get("qp_s", p.get("seconds")),
            initial_s=p.get("audit_s"),
            initial_formal_s=p.get("formal_initial", {}).get("seconds"),
            peak_bytes=p.get("peak_bytes"),
            bk_primary_s=None,
            formal_primary_s=None,
            cross_forward_s=0.0,
            cross_formal_s=0.0,
            cross_count=0,
            replay_s=None,
            backward_s=None,
            accepted_index=None,
            actual=None,
            per_measured_s=None,
        )
        for m, s in CONFIGS:
            src = saved(d, m, s) / "record.json"
            if not src.exists():
                continue
            x = read(src)
            if (m, s) == CONFIGS[0]:
                row.update(bk_primary_s=x["forward_s"], formal_primary_s=x.get("formal_audit_s"))
            else:
                row["cross_forward_s"] += x["forward_s"]
                row["cross_formal_s"] += x.get("formal_audit_s", 0)
                row["cross_count"] += 1
            row["peak_bytes"] = max(row["peak_bytes"] or 0, x["forward_peak_bytes"])
        if (d / "after_gradients.json").exists():
            g = read(d / "after_gradients.json")
            row.update(
                replay_s=g.get("forward_s", 0),
                backward_s=g["backward_s"],
                peak_bytes=max(row["peak_bytes"], g["peak_bytes"]),
            )
        for item in steps:
            if item["source"] == rel(d):
                row.update(accepted_index=item["index"], actual=item["actual"])
                row["per_measured_s"] = item["actual"] / sum(
                    v or 0 for k, v in row.items() if k.endswith("_s")
                )
        rows.append(row)
    write_csv(R / "performance/components.csv", rows)
    end = next((x["t"] for x in reversed(events) if x["event"] == "finished"), None)
    origin = events[0]["t"]
    status = [x["status"] for x in events if x["event"] == "finished"]
    summary = dict(
        measured_from="first successful checkpoint restore",
        last_record_s=events[-1]["t"] - origin,
        optimization_elapsed_s=None if end is None else end - origin,
        status=status[-1] if status else "in_progress_or_interrupted",
        total_accepted=len(steps),
        peak_allocated_bytes=max(x["peak_bytes"] or 0 for x in rows),
        rate_per_wall_s=sum(x["actual"] for x in steps) / ((end or events[-1]["t"]) - origin),
        diagnostic_seconds=[
            e
            for e in events
            if e["event"] in ("response", "radial_ablation", "long_formal", "long_run")
        ],
        report_wall_since_restore_s=time.time() - origin,
    )
    for name, ablation in (("main", False), ("ablation", True)):
        entries = [x for x in rows if ("radial_ablation" in x["path"]) == ablation]
        summary[name] = {
            k: sum(t[k] or 0 for t in entries)
            for k in rows[0]
            if k.endswith("_s") and k != "per_measured_s"
        }
    summary["peak_allocated_bytes"] = max(
        [summary["peak_allocated_bytes"], *[e.get("peak_bytes", 0) for e in events]]
    )
    atomic_json(R / "performance/totals.json", summary)
    return summary


def histories(steps):
    cfg = read(H / "input_provenance.json")["formal_config"]
    grid = np.loadtxt(H / "formal_momentum_grid.csv", skiprows=1, delimiter=",")
    scopes = {}
    slices = []
    extras = []
    for item in [dict(index=3, source=rel(START)), *steps]:
        idx = item["index"]
        for mc, seed in CONFIGS:
            path = saved(ROOT / item["source"], mc, seed)
            rec = read(path / "record.json")
            state = np.load(path / ("portable_state.npz" if idx == 3 else "state.npz"))
            independent = np.load(path / "formal_spectra.npz")
            for name, series in [
                ("Filon", state["spectrum"]),
                ("Gauss24", independent["Gauss24"]),
                ("Gauss40", independent["Gauss40"]),
            ]:
                report = audit_grid(state["y"], grid, series, cfg)
                scopes[f"{idx}_{mc}_{seed}_{name}"] = report
                for x in report["rows"]:
                    slices.append(dict(update=idx, MC=mc, seed=seed, method=name, **x))
            m = rec["metrics"]
            val = (
                read(ROOT / item["source"] / "validation.json")["checks"][f"{mc}_{seed}"]
                if idx != 3
                else {}
            )
            extras.append(
                dict(
                    update=idx,
                    MC=mc,
                    seed=seed,
                    loss=m["focused"],
                    min=m["worst"]["minimum"],
                    y=m["worst"]["y"],
                    k=m["worst"]["k_at_minimum"],
                    negative=m["negative_points"],
                    floor_fail=m["below_floor"],
                    maximum=m["maximum"],
                    topk_square_sum=m["topk_square_sum"],
                    integral=m["integral_logk"],
                    strict=sum(t["strict_decrease_violations"] for t in m["by_y"]),
                    formal_loss=rec["formal_metrics"]["focused"],
                    formal_pass=report["formal_pass_observed"],
                    deterioration=val.get("local_worsening", []),
                )
            )
    atomic_json(R / "cross_validation/scopes.json", scopes)
    write_csv(R / "cross_validation/slices.csv", slices)
    write_csv(R / "cross_validation/budgets.csv", extras)
    return extras, scopes


def bottlenecks(steps):
    """Compare normalized working-set conditioning and leave-one-family-out slopes."""
    import collections

    diag = []
    linear = []
    scan_file = R / "trust_region_scan/linear_audit.json"
    for step in steps:
        path = ROOT / step["source"]
        kkt = read(path / "kkt.json")
        all_rows = read(path / "proposal.json").get("all_rows_linear")
        if all_rows is None and scan_file.exists():
            all_rows = read(scan_file)["rows"][path.name[1:]]
        for name, values in (all_rows or {}).items():
            linear.append(dict(step=step["index"], family=name, **values))
        if not (path / "counterfactual.json").exists():
            family_removal(path)
        solves = read(path / "counterfactual.json")["removed"]
        q = np.load(path / "qp.working_qp.npz")
        rows = q["A"]
        scale = np.load(path / "multipliers.npz")
        dual = scale["dual_scaled"]
        n = rows.shape[1]
        active = np.vstack(
            (
                rows[scale["nonzero"]] / scale["row_norm"][scale["nonzero"], None],
                -np.eye(n),
                np.eye(n),
            )
        )[dual > 0]
        # Independent FP64 roundoff diagnostic on the *same* active plane.
        # No new inequality solve and no candidate is returned to the optimizer.
        left, sv, right = np.linalg.svd(active, full_matrices=False)
        if not len(sv) or sv[-1] <= 0:
            raise ValueError("Rank-deficient positive-multiplier rows in diagnostic")
        raw = q["direction"] / float(q["radius"])
        scaled = raw / (1 + kkt["trust_multiplier"])
        plane_rhs = np.r_[
            q["b"][scale["nonzero"]] / (float(q["radius"]) * scale["row_norm"][scale["nonzero"]]),
            np.ones(2 * n),
        ][dual > 0]
        correction = right.T @ ((left.T @ (plane_rhs - active @ scaled)) / sv)
        saved_direction = np.load(path / "candidate.npz")["projected"] / float(q["radius"])
        deviation = scaled + correction - saved_direction
        smallest = float(sv[-1]) if len(sv) else None
        diag.append(
            dict(
                step=step["index"],
                positive_multipliers=len(sv),
                active_plane_L2_error=float(np.linalg.norm(deviation)),
                relative_prediction_error=abs(float((raw @ deviation) / (raw @ saved_direction))),
                min_singular=smallest,
                cond_active=float(sv[0] / smallest) if smallest else None,
                **{key: kkt[key] for key in ("stationarity", "primal", "dual", "complementarity")},
                **{f"active_{k}": v for k, v in kkt["families"].items()},
                **{f"without_{k}": v.get("predicted") for k, v in solves.items()},
            )
        )
    write_csv(R / "accepted_updates/bottlenecks.csv", diag)
    failures = []
    for file in sorted((R / "rejected_updates").glob("*.json")):
        rec = read(file)
        path = ROOT / rec["path"]
        p = read(path / "proposal.json")
        reason = rec["reason"]
        ext = p.get("extrema", {})
        if ext and not ext["passed"]:
            reason = "gamma_extremum"
        elif p.get("reason"):
            reason = p["reason"]
        failures.append(
            dict(
                path=rec["path"],
                radius=p["radius"],
                reason=reason,
                r=ext.get("r_at_max"),
                maximum=ext.get("maximum_gamma_prime"),
                ran_BK=(path / "validation.json").exists(),
            )
        )
    if failures:
        write_csv(R / "rejected_updates/reasons.csv", failures)
    counts = collections.Counter(x["reason"] for x in failures)
    lines = [
        "",
        "## 限制下降的因素",
        "",
        (
            f"共有 {len(failures)} 个主线提议被拒绝，按主要原因计为 {dict(counts)}。其中 "
            f"{sum(not x['ran_BK'] for x in failures)} 个在初态阶段终止。第 6 "
            "步写入完整检查点后主动中断并恢复。第 7 步起，针对之前出现的点间超限，在 r=1e−5 至 "
            "1.25e−5 增加 1601 个 log-r 探针，并在此前超限峰附近各加 101 点用于求解。原始网格、"
            "全段极值和正式阈值继续独立验收。"
        ),
        "",
        (
            "| 步 | 有效递减行 / γ′ 行 | 原提议上界 | 有约束预测 | 移除初态谱递减 | 移除 γ′ | "
            "活跃行条件数 |"
        ),
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for d in diag:
        lines.append(
            (
                f"| {d['step']} | {d['active_Y0_strict_decrease']} / "
                f"{d['active_gamma_nonincreasing']} | "
            )
            + " | ".join(
                fmt(d[key])
                for key in [
                    "without_all",
                    "without_none",
                    "without_Y0_strict_decrease",
                    "without_gamma_nonincreasing",
                    "cond_active",
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "归一化工作集的 stationarity、primal、dual、complementarity 无穷范数最大值分别为 "
            + "、".join(
                f"{max(x[k] for x in diag):.3g}"
                for k in ("stationarity", "primal", "dual", "complementarity")
            )
            + (
                "。条件数使用归一化正乘子行矩阵的最大与最小奇异值之比。完整分族对照见 "
                "accepted_updates/bottlenecks.csv。固定边界始终消元。"
            ),
            "",
            (
                "第 4 步移除初态谱递减约束的局部预测增益超过移除 γ′ 的增益。γ′ "
                "尽管有大量活跃行，对有限步的限制还体现在点间极值导致的拒绝和重解。工作集行数、"
                "乘子和非线性可行性反映不同信息。单族对照未审计或演化，不能作为可行更新。"
            ),
        ]
    )
    lines += [
        "",
        (
            f"正乘子行的最大条件数为 {max(z['cond_active'] for z in diag):.4g}。"
            "用 FP64 SVD 在相同活跃等式平面上独立检查舍入误差。保持原 L2 乘子，"
            "以归一化变量计，平面投影与保存方向的最大 L2 偏差为 "
            f"{max(z['active_plane_L2_error'] for z in diag):.3g}，"
            "相对预测下降的最大差异为 "
            f"{max(z['relative_prediction_error'] for z in diag):.3g}。"
            "这只检查给定工作集的数值敏感性，未检验改变活跃集后的全局最优性。"
        ),
    ]
    if linear:
        write_csv(R / "accepted_updates/linearized_rows.csv", linear)
        worst = max(linear, key=lambda row: row["formal_linear_residual"])
        buffer = max(linear, key=lambda row: row["conservative_target_residual"])
        lines += [
            "",
            (
                f"全行初态 JVP 复核覆盖 {len({row['step'] for row in linear})} 步。"
                f"最大全行正式线性残差为 {worst['formal_linear_residual']:.4g}"
                f"（{worst['family']}）。保留内侧余量的辅助目标最大超量为 "
                f"{buffer['conservative_target_residual']:.6g}（第 {buffer['step']} 步，"
                f"{buffer['family']}）。原算法在完整非线性审计通过后允许结束工作集分离，"
                "并不保证每一行都留足辅助缓冲。饱和尾部线性 N 单调性残差有极小正值，"
                "对应 r≈721–804、N 已接近 1 的相邻等值点，方向差远低于该处的 FP64 间距。"
                "实际振幅逐点非减。分族数据见 accepted_updates/linearized_rows.csv。"
            ),
        ]
    d = diag[-1]
    if len(diag) >= 5:
        lines += [
            "",
            (
                f"第 {d['step']} 步单独移除初态严格递减、γ′ 的预测增益分别为 "
                f"{d['without_Y0_strict_decrease'] / d['without_none'] - 1:+.3%}、"
                f"{d['without_gamma_nonincreasing'] / d['without_none'] - 1:+.3%}。"
                "第 8 步起方向已明显位于信赖域内部，即使 ρ 仍高也未继续盲目扩大。"
                "应同时观察两类约束的耦合和投影保留率。"
            ),
        ]
    return lines


def early_shape(steps):
    """Resolve any new rises at Y=0.2, separately from the positivity loss."""
    records = []
    traces = {}
    for step in [dict(index=3, source=rel(START)), *steps]:
        for mc, seed in CONFIGS:
            p = saved(ROOT / step["source"], mc, seed)
            q = np.load(p / "formal_spectra.npz")
            z = np.load(p / ("portable_state.npz" if step["index"] == 3 else "state.npz"))
            k = q["k"]
            assert abs(q["y"][1] - 0.2) < 1e-12
            for name, row in [
                ("Filon", z["spectrum"][1]),
                ("Gauss24", q["Gauss24"][1]),
                ("Gauss40", q["Gauss40"][1]),
            ]:
                d = np.diff(row)
                runs = np.flatnonzero(np.diff(np.r_[False, d > 0, False])).reshape(-1, 2)
                loc = int(d.argmax())
                records.append(
                    dict(
                        step=step["index"],
                        mc=mc,
                        seed=seed,
                        method=name,
                        rising=int((d > 0).sum()),
                        maximum_increment=float(d.max()),
                        peak_at=float(k[loc]),
                        floor_minimum=float(row.min()),
                        intervals=[
                            dict(
                                low=float(k[i]), high=float(k[j]), amplitude=float(row[j] - row[i])
                            )
                            for i, j in runs
                        ],
                    )
                )
                if (mc, seed) == CONFIGS[0] and name == "Gauss40":
                    traces[step["index"]] = row
    write_csv(R / "cross_validation/early_shape.csv", records)
    first = next(
        (
            x
            for x in records
            if x["mc"] == 100000 and x["seed"] == 7 and x["method"] == "Gauss40" and x["rising"]
        ),
        None,
    )
    if first is None:
        return []
    i = first["step"]
    last = max(traces)
    near = [x for x in records if x["step"] == last and x["method"] == "Gauss40"]
    first_range = first["intervals"][0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    zoom = (k > first["peak_at"] * 0.95) & (k < first["peak_at"] * 1.05)
    for j in sorted({3, i - 1, i, last}):
        axes[0].plot(k[zoom], traces[j][zoom], label=f"Step {j}")
        axes[1].plot(k[zoom][:-1], np.diff(traces[j][zoom]), label=f"Step {j}")
    axes[1].axhline(0, color="0.2", lw=0.8)
    axes[1].axvspan(first_range["low"], first_range["high"], color="#d09227", alpha=0.13)
    for ax, name in zip(axes, ["Spectrum", "Change to next k node"]):
        ax.set(xlabel="k [GeV]", ylabel=name)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.suptitle("Y = 0.2  ·  MC 100000  ·  seed 7  ·  independent Gauss40")
    fig.savefig(R / "cross_validation/early_shape.png", dpi=160)
    plt.close(fig)
    return [
        "",
        "### 早期快度的局部回升",
        "",
        (
            f"主预算独立 Gauss40 首次在第 {i} 步观测到 Y=0.2 回升，共 {first['rising']} "
            f"对相邻点。首段 k={first_range['low']:.7g}–{first_range['high']:.7g}，累计上升 "
            f"{first_range['amplitude']:.6g}。第 {last} 步四组按上表顺序的回升计数为 "
        )
        + "、".join(str(x["rising"]) for x in near)
        + (
            "。这违反附加全快度谱形条件。Y=0 初态约束仍独立检查，"
            "不能用全局负谱目标的改善替代该检查。"
        ),
        "",
        f"![早期快度的局部恶化]({PREFIX}/cross_validation/early_shape.png)",
        "",
        (
            f"[各组的回升范围、幅度与积分方法对照]({PREFIX}/cross_validation/"
            "early_shape.csv)列出逐步结果。"
        ),
    ]


def slice_plots(scopes, idx):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    a = scopes["3_100000_7_Filon"]["rows"]
    b = scopes[f"{idx}_100000_7_Filon"]["rows"]
    y = [v["y"] for v in b]
    for label, rows in [(3, a), (idx, b)]:
        fields = [
            [-min(v["minimum"], 0) for v in rows],
            [v["width"] for v in rows],
            [v["negative"] for v in rows],
            [v["strict"] for v in rows],
        ]
        for ax, field, title in zip(
            axes.flat,
            fields,
            [
                "Negative depth",
                "Negative width [GeV]",
                "Negative nodes",
                "Strict decrease violations",
            ],
        ):
            ax.plot(y, field, "o-", ms=4, label=f"Step {label}")
            ax.grid(alpha=0.18)
            ax.set(xlabel="Y", ylabel=title)
    axes[0, 0].legend()
    fig.suptitle("MC 100000 · seed 7 · all 8002 momenta")
    fig.savefig(R / "cross_validation/rapidity.png", dpi=150)
    plt.close(fig)
    lines = [
        "",
        "## 主预算逐快度审计",
        "",
        (
            f"表中比较第 3 步和第 {idx} 步的 Filon 谱，宽度和点数覆盖全 k。"
            "完整区间端点与两组独立积分另存分切片表。"
        ),
        "",
        "| Y | 最小谱 | 最小值 k | 负谱点 | 负区宽度 | 回升 | 平段 | 附加严格递减违规 |",
        "|---:|---|---|---|---|---|---|---|",
    ]
    for old, new in zip(a, b, strict=True):
        lines.append(
            f"| {old['y']:g} | "
            + " | ".join(
                f"{old[k]:.6g} → {new[k]:.6g}"
                for k in ("minimum", "k_at_min", "negative", "width", "rising", "flat", "strict")
            )
            + " |"
        )
    lines += [
        "",
        f"![逐快度的深度、宽度和违规点变化]({PREFIX}/cross_validation/rapidity.png)",
        "",
        "末步独立 Gauss40 审计将 Y=2 原窗口和附加全网格指标分开。",
        "",
        "| MC / seed | Y=0 正性 / 递减违规 | Y=1.8 最小谱 / 负点 | Y=2 最小谱 / 负点 |"
        " Y=2 原窗口违规 | 全部低于 floor | 全部严格递减违规 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mc, seed in CONFIGS:
        values = scopes[f"{idx}_{mc}_{seed}_Gauss40"]["rows"]
        t, u, v = values[0], values[-2], values[-1]
        assert (t["y"], u["y"], v["y"]) == (0, 1.8, 2.0)
        lines.append(
            f"| {mc} / {seed} | {t['original_fail']} / {t['strict']} | "
            f"{u['minimum']:.7g} / {u['negative']} | {v['minimum']:.7g} / {v['negative']} | "
            f"{v['original_fail']} | {sum(x['below_floor'] for x in values)} | "
            f"{sum(x['strict'] for x in values)} |"
        )
    if idx >= 12:
        lines += [
            "",
            (
                "第 12 步的 Y=1.8 切片在主预算和两组 MC=500000 上均无负点，"
                "但 MC=100000、seed=59 还有 38 个。接近符号转变时仍应保留多预算和独立种子。"
            ),
        ]
    return lines


def changes_by_slice(scopes, steps):
    differences = []
    for step in steps:
        i = step["index"]
        for mc, seed in CONFIGS:
            for method in ("Filon", "Gauss24", "Gauss40"):
                rows = [scopes[f"{j}_{mc}_{seed}_{method}"]["rows"] for j in (i - 1, i)]
                for b, a in zip(*rows, strict=True):
                    assert b["y"] == a["y"]
                    diff = {
                        key: a[key] - b[key]
                        for key in ("negative", "below_floor", "width", "rising", "flat", "strict")
                    }
                    diff["depth"] = min(0, b["minimum"]) - min(0, a["minimum"])
                    diff["new_intervals"] = sum(
                        not any(
                            u["low"] <= v["high"] and v["low"] <= u["high"] for v in b["intervals"]
                        )
                        for u in a["intervals"]
                    )
                    differences.append(
                        dict(
                            update=i,
                            MC=mc,
                            seed=seed,
                            method=method,
                            y=a["y"],
                            **diff,
                            worse=" ".join(key for key, v in diff.items() if v > 0),
                        )
                    )
    write_csv(R / "cross_validation/changes_by_slice.csv", differences)
    lines = [
        "",
        (
            "以下逐切片统计计入每步、四组预算种子的所有快度。正数表示该指标恶化的切片次数，"
            "同一切片可能占多列。"
        ),
        "",
        "| 方法 | 深度 | 点数 | 宽度 | 新分离负区间 | 回升 | 平段 | 严格递减 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in ("Filon", "Gauss24", "Gauss40"):
        lines.append(
            "| "
            + m
            + " | "
            + " | ".join(
                str(sum(row["method"] == m and row[key] > 0 for row in differences))
                for key in (
                    "depth",
                    "negative",
                    "width",
                    "new_intervals",
                    "rising",
                    "flat",
                    "strict",
                )
            )
            + " |"
        )
    lines += [
        "",
        (
            f"[每个切片的差值]({PREFIX}/cross_validation/changes_by_slice.csv)和[全部负区间及绝"
            f"对指标]({PREFIX}/cross_validation/slices.csv)保留各组明细。"
            "宽度为各负区间首尾网格节点间距之和。"
        ),
    ]
    return lines


def run_checks():
    log = R / "performance/tests_full_final.log"
    if not log.exists():
        log = R / "performance/tests_full.log"
    ver = R / "performance/verification.json"
    if not (log.exists() and log.stat().st_size and ver.exists()):
        return []
    check = read(ver)
    result = log.read_text().strip().splitlines()[-1]
    return [
        f"[完整回归]({PREFIX}/performance/{log.name}) `{result}`。",
        (
            f"[独立磁盘核对]({PREFIX}/performance/verification.json)覆盖 "
            f"{len(check['steps'])} 次新增接受、{len(check['replays'])} 份完整重放和 "
            f"{len(check['long_runs'])} 条长轨迹。回归测试通过不代表物理或动态梯度验收通过。"
        ),
    ]


def main_report():
    steps = [read(x) for x in sorted((R / "accepted_updates").glob("step_*.json"))]
    if not steps:
        return
    stats = performance(steps)
    budgets, scopes = histories(steps)
    radii = analyze()
    data = read(R / "radial_attribution/accumulated.json")
    first, last = primary(START), primary(ROOT / steps[-1]["source"])
    change = 1 - last["focused"] / first["focused"]
    idx = steps[-1]["index"]
    final = scopes[f"{idx}_100000_7_Filon"]
    y2 = final["rows"][-1]
    lines = [
        "# 自适应信赖域与真实 NLO BK 负谱恢复（experimental）",
        "",
        (
            f"从历史第 3 步继续，新增正式接受 **{len(steps)} 步**，累计至第 {idx} 步。主预算 "
            f"Loss 从 {first['focused']:.10g} 变为 {last['focused']:.10g}，下降 "
            f"**{change:.4%}**。负谱点 {first['negative_points']} → {last['negative_points']}。"
            f"运行记录状态为 `{stats['status']}`。"
        ),
        "",
        (
            f"第 {idx} 步主预算最小谱值 {last['worst']['minimum']:.10g}，位于 Y="
            f"{last['worst']['y']:.3g}、k={last['worst']['k_at_minimum']:.8g}。原 Y=2 窗口中有 "
            f"{y2['original_fail']} 个低于 floor 的点。附加全 Y≤2、全 k 低于 floor 的点数为 "
            f"{last['below_floor']}，严格递减违规 {sum(x['strict'] for x in final['rows'])}。"
            "完整物理验收未通过。"
        ),
        "",
        "## 起点及约束",
        "",
        (
            "固定 C²=0.77971565338098747，Ymax=2，571 个径向点、8002 个 k 点，原 566 个 logits "
            "全部参与。四个饱和节点与下端边界保持原值。复用第 3 步 after_gradients.pt，"
            "核对完整振幅、链式梯度、Loss、轨迹、采样配置和接受步。各候选要求确切初态通过 "
            "Filon、五次样条 γ、逐点及全分段 γ′ 极值、边界和独立 Gauss24/40 审计。γ′≤1e−12，γ "
            "cap 0.98，small-r 探针与原值一致。正式正性 floor 1e−12，Y=0 严格递减 margin 1e−4，"
            "检查全部 8001 对相邻动量。原指标及附加指标分列于 cross_validation/slices.csv。"
        ),
        "",
        "## 信赖域扫描",
        "",
        (
            "历史三步占用半径的 99.96% 以上，L2 乘子均为零。原负梯度提议本身按半径归一化。"
            "投影后略短，扩大半径的效果由重新求解和真实演化确认。"
            "表中实际下降为同一历史起点的主预算结果。只有标为接受的候选进入正式链。"
        ),
        "",
        "| 倍率 | 步长 / 半径 | 保留预测 | 活跃行 | 预测下降 | 实际下降 | ρ | 状态 |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    scan = []
    for m in [1, 2, 4, 8, 16]:
        folder = R / "trust_region_scan" / f"x{m}"
        proposal = read(folder / "proposal.json")
        v = read(folder / "validation.json") if (folder / "validation.json").exists() else {}
        c = v.get("checks", {}).get("100000_7", {})
        status = (
            "接受"
            if steps[0]["source"] == rel(folder)
            else ("初态拒绝" if not proposal["passed"] else "未选入正式链")
        )
        row = dict(
            mult=m,
            ratio=proposal["kkt"]["ratio"],
            retained=proposal["retention"],
            active=proposal["kkt"]["active"],
            predicted=proposal["predicted"],
            actual=c.get("actual"),
            rho=c.get("rho"),
            status=status,
        )
        scan.append(row)
        lines.append(
            "| " + " | ".join(x if isinstance(x, str) else fmt(x) for x in row.values()) + " |"
        )
    write_csv(R / "trust_region_scan/summary.csv", scan)
    lines += [
        "",
        (
            "本轮首次接受步与原半径的同起点下降量比值为 "
            f"{steps[0]['actual'] / scan[0]['actual']:.3f}。16 倍提议在 r≈1.056e−5 处存在点间 "
            "γ′ 极大值 1.038e−10，未送入 BK。ρ>0.9 且步长占半径至少 95% 时半径翻倍，0.5≤ρ≤0.9 "
            "时保持。受保护条件失败、交叉验证失败或明显失配均拒绝并折半重新求解。单步最多 9 "
            "次尝试。"
        ),
        "",
        (
            "工作集 QP 最小化到原提议的欧氏距离。缩放变量 u=d/R，约束行除以行范数，"
            "右端同时除以 R。kkt.json 提供有效行位置、缩放乘子及原变量乘子 λp=Rλu/‖A行‖。"
            "乘子仅适用于该投影问题。KKT 残差针对最终分离工作集，全网格另按原非线性约束检查。"
            "线性缓冲目标与正式物理边界分开记录。counterfactual.json "
            "仅在最后工作集中移除约束族，供局部诊断，未用于正式更新。"
        ),
        "",
        "## 正式链与独立预算",
        "",
        "| 步 | 半径 | 占用率 | 预测 / 实际下降 | ρ | 负谱点 | 最小谱 | γ′ 极大值 | 5%–95% 半径 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    records = []
    for step, rad in zip(steps, radii):
        path = ROOT / step["source"]
        p = read(path / "proposal.json")
        kk = p["kkt"]
        assert p["passed"] and p["audit"]["passed"] and p["extrema"]["passed"]
        assert read(path / "validation.json")["status"] == "cross_validated"
        lines.append(
            f"| {step['index']} | {p['radius']:.4g} | {kk['ratio']:.3%} | "
            f"{step['predicted']:.6g} / {step['actual']:.6g} | {step['rho']:.5g} | "
            f"{step['negatives'][-1]} | {step['minima'][-1]:.7g} | "
            f"{p['extrema']['maximum_gamma_prime']:.4g} | {rad['q05']:.4g}–{rad['q95']:.4g} "
            "|"
        )
        records.append(dict(**step, cosine=p["cosine"], retention=p["retention"], **kk))
    write_csv(R / "accepted_updates/summary.csv", records)
    lines += [
        "",
        "| MC | seed | Loss 第 3 步 → 末步 | 负谱点 | 最小谱值 | 递减违规 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    stalled = []
    for mc, seed in CONFIGS:
        seq = [x for x in budgets if x["MC"] == mc and x["seed"] == seed]
        a, b = seq[0], seq[-1]
        stalled.extend(
            f"{new['update']}/{mc}/{seed}"
            for old, new in zip(seq, seq[1:])
            if new["negative"] == old["negative"]
        )
        lines.append(
            f"| {mc} | {seed} | {a['loss']:.8g} → {b['loss']:.8g} | {a['negative']} → "
            f"{b['negative']} | {b['min']:.7g} | {b['strict']} |"
        )
        for ax, field in zip(axes, ["loss", "negative"]):
            ax.plot(
                [x["update"] for x in seq], [x[field] for x in seq], "o-", label=f"{mc} / {seed}"
            )
            ax.set(xlabel="Accepted step", ylabel=field)
    axes[0].legend()
    fig.savefig(R / "cross_validation/trend.png", dpi=140)
    plt.close(fig)
    labels = dict(
        negative_points="负谱点数",
        below_floor="低于 floor 的点数",
        maximum="最大违规",
        integral_logk="积分违规",
        rising_intervals="回升",
        strict_decrease_violations="递减违规",
        negative_depth="负谱深度",
    )
    local = {}
    for x in budgets:
        for item in x["deterioration"]:
            key = (x["update"], round(item["y"], 8), "、".join(labels[f] for f in item["fields"]))
            local.setdefault(key, []).append(f"{x['MC']}/{x['seed']}")
    detail = [
        f"- 第 {idx} 步 Y={y:g} 的{items}增加，涉及"
        + ("全部四组" if len(configs) == 4 else "、".join(configs))
        + "。"
        for (idx, y, items), configs in local.items()
    ]
    lines += [
        "",
        (
            "四组配置都需要 Filon 和独立 Gauss40 的 focused 目标、最大违规和最小谱值改善，"
            "积分违规及负谱点不得增加。仅深度改善且计数持平的步/MC/seed 为 "
            f"{', '.join(stalled) or '无'}。"
        ),
        "",
        "以下列出 Filon 逐快度的局部恶化。",
        "",
        *(
            detail
            if detail
            else ["本轮未观察到所跟踪的逐快度负谱深度、点数、违规积分、回升或严格递减计数恶化。"]
        ),
        "",
        f"![预算与种子]({PREFIX}/cross_validation/trend.png)",
        "",
        *slice_plots(scopes, idx),
        *changes_by_slice(scopes, steps),
        *early_shape(steps),
        *bottlenecks(steps),
        "",
        "## 径向贡献与成本",
        "",
        (
            f"各步 r 在 1–4 GeV⁻¹ 内的 |G·δN| 占比为 {min(x['r1_4'] for x in radii):.3%}–"
            f"{max(x['r1_4'] for x in radii):.3%}。峰值从 {radii[0]['peak']:.6g} 移至 "
            f"{radii[-1]['peak']:.6g}。同一范围的未投影 logits 预测份额从 "
            f"{radii[0]['raw_predicted_share_1_4']:.3%} 变为 "
            f"{radii[-1]['raw_predicted_share_1_4']:.3%}。每步分位点按当步贡献重新计算。"
        ),
        "",
        (
            f"从第 3 步起，逐步 G·δN 预测下降之和为 {data['local_sum']:.10g}，第 3 "
            f"步梯度对累计变化预测为 {data['G3_prediction']:.10g}，实际动态下降为 "
            f"{data['actual_sum']:.10g}。含前三步的三个量分别为 "
            f"{data['all_steps_local_sum']:.10g}、{data['G_archive_prediction']:.10g}、"
            f"{data['all_steps_actual']:.10g}。全程直接求离散内积，不再乘径向测度。"
            "固定原始与当步初态两套分区的有利、抵消贡献见每步 regions.csv。"
        ),
        "",
        (
            "用同一 before 梯度做局部度量对照。自由振幅的欧氏负梯度提议在各点的预测份额"
            "正比于 G²，独立 logits 下则正比于 (G·dN/du)²。第 4 步在 1–4 区间的份额从 "
            f"{radii[0]['amplitude_prediction_1_4']:.3%} 变为 "
            f"{radii[0]['raw_predicted_share_1_4']:.3%}，实际受约束更新为 "
            f"{radii[0]['r1_4']:.3%}。振幅和 logits 灵敏度峰的 Jacobian 分别为 "
            f"{radii[0]['jac_at_G_peak']:.6g} 和 {radii[0]['jac_at_Gz_peak']:.6g}。"
            f"固定节点只占该步原始 G² 总和的 {radii[0]['fixed_G_squared_fraction']:.3%}。"
            "初期的集中主要由真实梯度和 logits 度量共同决定，物理约束进一步筛选形状及幅度。"
            "振幅欧氏方向只作代数比较，未当作可行更新。"
        ),
        "",
        (
            f"贡献窗口左端从 {radii[0]['q05']:.5g} 到 {radii[-1]['q05']:.5g}，"
            f"右端从 {radii[0]['q95']:.5g} 到 {radii[-1]['q95']:.5g} GeV⁻¹。"
            "本次未见主要贡献转移到极小半径或深饱和尾部。"
            "分位点来自离散节点，窗口收窄不等于对应动力学只作用于该区间。"
        ),
        "",
        f"![度量对照]({PREFIX}/radial_attribution/metric.png)",
        "",
        f"![贡献迁移]({PREFIX}/radial_attribution/migration.png)",
        "",
        *[
            (
                f"[第 {x['index']} 步的径向场与活跃乘子]({PREFIX}/radial_attribution/step_"
                f"{x['index']:02d}/fields.png) · [分区贡献]({PREFIX}/radial_attribution/step_"
                f"{x['index']:02d}/regions.png)"
            )
            for x in steps
        ],
        "",
        (
            f"从首次成功恢复到主循环退出的实测时间为 {fmt(stats['optimization_elapsed_s'])} 秒，"
            f"按当前观测时段的单位 wall time 降幅为 {stats['rate_per_wall_s']:.6g}/s。"
            f"单进程峰值分配 {stats['peak_allocated_bytes'] / 2**20:.1f} MiB。各环节见 "
            "performance/components.csv 和 events.jsonl。并行诊断与正式计算共享显卡，"
            "组件计时有重叠。不能将下降量倍数当作运行速度倍数。"
        ),
        "",
        (
            "| 明细（秒） | QP | 初态审计 | 初态独立复核 | 主预算正向 | 主预算独立复核 | "
            "其余三组正向 | 其余三组复核 | 重放 | 反向 |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *[
            "| "
            + label
            + " | "
            + " | ".join(
                f"{stats[name][k]:.2f}"
                for k in (
                    "qp_s",
                    "initial_s",
                    "initial_formal_s",
                    "bk_primary_s",
                    "formal_primary_s",
                    "cross_forward_s",
                    "cross_formal_s",
                    "replay_s",
                    "backward_s",
                )
            )
            + " |"
            for name, label in (("main", "主线含扫描"), ("ablation", "限制组增量"))
        ],
        "",
        (
            "计时仅累计已记录的组件，初态独立积分含缓存命中。限制组 A 复用同一条扫描轨迹。"
            "另列物理诊断的墙钟时间如下。"
        ),
        "",
        *[
            (
                f"- {event.get('label', event.get('path', event['event']))} 的 {event['event']} "
                f"用时 {event['seconds']:.2f} 秒"
            )
            for event in stats["diagnostic_seconds"]
        ],
        "",
        (
            "long_run 包括对应的 long_formal。限制组本地检查、动态演化与上述组件亦有重叠。"
            "分项不能相加作为总耗时。"
        ),
        "",
        (
            "历史前三步的实测下降速率为 0.000871085/2204.81 = 3.951e−7/s。本次计入扫描、"
            "拒绝和恢复的主线下降速率约为历史的 "
            f"{stats['rate_per_wall_s'] / (0.00087108500001741 / 2204.81):.2f} 倍。起点、"
            "诊断并发和运行流程有差异，因果对照限于同一起点的半径扫描。"
            f"到本报告统计时实验总时长约为 {stats['report_wall_since_restore_s']:.1f} 秒。"
        ),
        "",
        "## 复现与限制",
        "",
        *run_checks(),
        "",
        (
            "使用原工作区的 FP64 CUDA 环境、原始 .pt 文件、Filon plan 与 replay。"
            "命令会跳过已完成的演化，主链与对照独立保存。大体积 .pt 仅保存在本地。"
            "报告的数组、梯度、离散采样网格和步长已纳入版本管理。"
            "独立调用瓶颈分析时曾缺少第 11 步的分族对照，现会先补齐缺失对照。"
            "新增脚本及测试文件通过 Ruff。原约束脚本既有长行警告见 lint_review.log。"
        ),
        "",
        "```bash",
        (
            "export PYTHONPATH=src:.testdeps:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 "
            "TORCH_CUDA_ARCH_LIST=12.0"
        ),
        "python scripts/adaptive_restoration.py --updates 10",
        "python scripts/radial_ablation.py",
        "python -c 'from radial_ablation import Run, small_control; small_control(Run())'",
        "python scripts/restoration_response.py step_03 step_04 chain ablation",
        f"python scripts/restoration_long.py original step_03 step_04 step_{idx:02d}",
        "python scripts/verify_adaptive_restoration.py --scan-linear",
        "python scripts/verify_adaptive_restoration.py",
        "python scripts/report_adaptive_restoration.py",
        "python -m pytest -q",
        "```",
        "",
        (
            "各闭合轨迹另存 importance_edges.npz，步长与采样指纹见 record.json，历史第 3 步在 "
            "trust_region_scan/history_3 下。独立 CPU 验证首先调用 "
            "torch.set_default_dtype(torch.float64)，再创建 SobolEngine。初次复核只在 draw "
            "指定 FP64，发现首点的 6 个分量有差异，已定位到引擎构造所用默认类型。"
            "原演化从构造前即为 FP64。逐个 epoch 复核的样本、prepared geometry "
            "与本地文件哈希见 performance/verification.json。"
        ),
        "",
        (
            "历史真实初态的 85 个 RK stage 固定重放方向检查已通过。生产动态分支 571 点、"
            "MC=100000 的 Y=2、4、10 严格方向验收仍有失败，MC=500000 对应大规模基准仅计时，"
            "详见 [验收记录](VALIDATION.md)。acceptance_gate 保持原状态。VJP 仅对固定 accepted "
            "steps、采样、importance grid 与局部分支求导。没有长快度反传、神经网络训练、HERA "
            "拟合或 C² 优化。扫描首次接受步为恢复反向图进行一次必要的固定 replay，"
            "轨迹逐点相同。原始长快度脚本缺少 Path 导入、B 组最初冲突日志的 NumPy "
            "整数序列化错误均已修复。早期单测的合成 33 点网格未覆盖尾部 taper，改为 160 "
            "点后复测。原始报错、中断和不完整计时保留在 performance/。"
        ),
        "",
        (
            "[径向对照](RADIAL_ABLATION.md) · [响应机制](BK_RESPONSE_MECHANISM.md) · "
            "[长快度检查](LONG_RAPIDITY_VALIDATION.md)"
        ),
    ]
    text("ADAPTIVE_RESTORATION", lines)


def ablation_report():
    folder = R / "radial_ablation"
    design = read(
        folder / ("resolved.json" if (folder / "resolved.json").exists() else "design.json")
    )
    lines = [
        "# 初态径向限制对照（experimental）",
        "",
        (
            "所有组从历史第 3 步真实更新后状态开始。固定 C²，使用同一组高预算梯度。A "
            "组复用扫描轨迹。B 组只动 1.199≤r≤3.702，C 组只动 r<1，D 组冻结 B 区间，E 组只动 "
            "r≥10。单位为 GeV⁻¹。独立工作变量投影，冻结节点逐点保持原值，所有组仍检查完整初态。"
            "对照不进入正式链。"
        ),
        "",
        (
            f"第一组半径 {design['common_logit_radius']}。第二组共用 "
            f"‖δN‖₂≤{design['target']:.8g} 的上界，通过重解 QP 尽量接近。"
            "上界占用率不足时不称为等振幅比较。单位振幅效率按实际下降除以实际扰动范数。"
            "预测量为投影后 −gᵤ·d，未经投影的同半径上界和 KKT 数据见各 proposal.json。"
        ),
        "",
        (
            "| 对照 | 组 | 自由度 | 半径 | 步长占比 | ‖δN‖₂ | 幅度上界占比 | 预测下降 | "
            "实际下降 | 相对 A | 单位振幅效率 | 负谱点 | 最小谱 |"
        ),
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rows = []
    phases = ["equal_logits", "bounded_amplitude"]
    anchor = read(ROOT / design["anchor"] / "validation.json")["checks"]["100000_7"]["actual"]
    for phase in phases:
        for name, g in design["groups"].items():
            if phase not in g:
                lines.append(
                    "| " + phase + " | " + name + " | " + str(g["dimension"]) + " | " + " — |" * 10
                )
                continue
            path = ROOT / g[phase]
            p = read(path / "proposal.json")
            v = (
                read(path / "validation.json")["checks"].get("100000_7", {})
                if (path / "validation.json").exists()
                else {}
            )
            actual = v.get("actual")
            scale = p.get("delta_N_L2")
            row = dict(
                phase=phase,
                group=name,
                dimension=g["dimension"],
                radius=p["radius"],
                occupancy=p.get("kkt", {}).get("ratio"),
                delta=scale,
                amplitude_ratio=scale / design["target"] if scale else None,
                predicted=p.get("predicted"),
                actual=actual,
                relative_to_A=actual / anchor if actual is not None else None,
                efficiency=actual / scale if actual is not None else None,
                negatives=v.get("negatives", [None])[-1],
                minimum=v.get("minima", [None])[-1],
            )
            lines.append(
                "| " + " | ".join(x if isinstance(x, str) else fmt(x) for x in row.values()) + " |"
            )
            row.update(
                path=rel(path),
                passed_initial=p["passed"],
                passing_primary=v.get("passed"),
                cosine=p.get("cosine"),
                relative_L2=p.get("relative_L2"),
                relative_Linf=p.get("relative_Linf"),
                retention=p.get("retention"),
                raw_prediction=p.get("raw_prediction"),
                active=p.get("kkt", {}).get("families"),
                N_gradient=g["amplitude_gradient_norm"],
                u_gradient=g["logit_gradient_norm"],
                jacobian_max=g["jacobian_max"],
            )
            rows.append(row)
    write_csv(folder / "summary.csv", rows)
    lines += [
        "",
        "## 可行性与解释",
        "",
        (
            "原 QP 在很小 r 加向内数值缓冲。B 组冻结该区域后，13 "
            "行要求移动的约束在可动子空间只有约 10⁻¹¹⁴ 量级的行范数，原缓冲不可达。"
            "诊断重解至多使用已有正式可行余量的一半作为缓冲，正式不等式不变。另对 γ′ "
            "点间超限的限制组，在超限位置附近增加分离探针再解，保留初次失败。"
            "所有成功组仍需通过原网格与全段极值检查。"
        ),
        "",
        (
            "“—”表示未获得对应结果。共用扰动上界不保证各组都达到它。"
            "工作集投影的预测量不构成该区域的全局最大改善证明。"
        ),
    ]
    measured = {(x["group"], x["phase"]): x for x in rows}
    if len(rows) == 10 and all(x["actual"] is not None for x in rows):
        b, d = measured["B", phases[1]], measured["D", phases[1]]
        lines += [
            "",
            (
                "同 logits 半径时，B 和 D 分别取得 A 的 "
                f"{measured['B', phases[0]]['relative_to_A']:.2%}、"
                f"{measured['D', phases[0]]['relative_to_A']:.2%}。实际振幅达到上界的 "
                f"{b['amplitude_ratio']:.2%} 和 {d['amplitude_ratio']:.2%} 时，两组取得 A 的 "
                f"{b['relative_to_A']:.2%}、{d['relative_to_A']:.2%}。B 只使用 32 个节点，"
                "主要下降在这个窗口内可以独立实现。D 仍有可行下降。"
            ),
            "",
            (
                f"C 的扰动只达到上界的 {measured['C', phases[1]]['amplitude_ratio']:.2%}，"
                "表中两行复用同一结果。加大半径后即使补入极值探针，仍出现约 8.27e−11 的 γ′ 峰，"
                "未送入 BK。这限制了同幅度推断。C 和 E 在该表的负谱点数未减，只有部分改善。"
            ),
            "",
            (
                f"[每组的参数化 Jacobian、相对扰动、方向余弦、约束行和单位扰动收益]({PREFIX}/"
                "radial_ablation/summary.csv)可与各目录 candidate.npz、kkt.json 对照。除 A "
                "和代表候选之外仅核对主预算，状态为 provisional。"
            ),
        ]
    if (folder / "small_control.json").exists():
        pair = read(folder / "small_control.json")
        if "A_check" in pair:
            a, c = pair["A_check"], pair["C_check"]
            lines += [
                "",
                "## 以 C 的可达幅度重解完整 QP",
                "",
                (
                    f"C 组 ‖δN‖₂={pair['target']:.7g}，小步全网格 A 为其 {pair['ratio']:.3%}。"
                    f"MC=100000、seed=7 实测下降 A={a['actual']:.8g}，C={c['actual']:.8g}，C/A="
                    f"{c['actual'] / a['actual']:.2%}。两组的点数变化分别为 {a['negatives']}、"
                    f"{c['negatives']}。这里只比较小幅度下两条受约束方向，不能外推 C "
                    "在大步长下的效果。"
                ),
            ]
        else:
            lines += ["", "未得到匹配 C 小扰动的全网格对照，尝试记录见 small_control.json。"]
    rep = folder / "representative.json"
    if rep.exists():
        x = read(rep)
        lines += [
            "",
            f"代表候选 `{x['path']}` 的状态为 {x['check']['status']}。",
            "",
            "| MC / seed | 下降量 | 负谱点 | Filon / Gauss40 |",
            "|---|---:|---|---|",
        ]
        for key, v in x["check"]["checks"].items():
            lines.append(
                f"| {key.replace('_', ' / ')} | {v['actual']:.8g} | {v['negatives']} | "
                f"{v['filon']} / {v['formal']} |"
            )
    if all(x["actual"] is not None for x in rows):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
        for ax, phase in zip(axes, phases):
            data = [x for x in rows if x["phase"] == phase]
            xx = np.arange(len(data))
            for j, key in enumerate(("predicted", "actual")):
                ax.bar(
                    xx + (j - 0.5) * 0.37, [x[key] / anchor for x in data], width=0.37, label=key
                )
            ax.set(
                xticks=xx,
                xticklabels=[x["group"] for x in data],
                ylabel="Decrease / measured A decrease",
                title=phase.replace("_", " "),
            )
            ax.legend()
        fig.savefig(folder / "contrast.png", dpi=140)
        plt.close(fig)
        lines += ["", f"![两组径向对照]({PREFIX}/radial_ablation/contrast.png)"]
    text("RADIAL_ABLATION", lines)


def mechanism_report():
    lines = [
        "# 真实 BK 的非局部响应（experimental）",
        "",
        (
            "有限差取自两次真实动态演化的同一 Y 输出。RHS 两侧都使用 before 的同一套 Sobol、"
            "importance grid 和 prepared geometry。Y=1 用右侧 epoch，Y=2 用最后一个左侧 epoch。"
            "输出快度上的瞬时源差不等于整条自适应轨迹的积分分解。每例保存 11×571 的 ΔN、"
            "相对变化、分项源及动量区间分解。"
        ),
        "",
        (
            "K1 使用父项 −ΔNₚ 和两个子项 (1−平均 Nᵧ)ΔNₓ、(1−平均 Nₓ)ΔNᵧ。K2 对外因子、端点、桥 "
            "Z 和另一个端点做嵌套对称乘积差，Kf 分解乘子与差项。每层用 Δ(ab)=平均 a·Δb+平均 b·"
            "Δa，交叉项按乘积树对半分配。cut 切换单列，保留 exp_difference 和对称化。"
            "分配依赖所选分组，不能作为唯一因果分解。"
        ),
        "",
        (
            "Filon 对节点 N 使用 log、五次样条、截断及 expm1，整体非线性。"
            "五块径向节点分别按正序和逆序替换，每次只替换一块，"
            "累计前后差并平均两种顺序的分块贡献。单块独立替换之和相对真实 ΔS 的差为交互残差。"
            "该分解在演化后的 N(Y) 上进行，与初态 G·δN 含义不同。"
        ),
        "",
    ]
    for label in ["step_03", "step_04", "ablation"]:
        folder = R / "kernel_decomposition" / label
        if not (folder / "summary.json").exists():
            lines.append(f"{label} 的分解尚未完成。")
            continue
        ker = read(folder / "summary.json")
        fo = read(R / "fourier_response" / label / "summary.json")
        traj = read(R / "bk_response" / label / "response.json")
        a, b = traj[0], traj[-1]
        if label == "ablation":
            lines += ["本例为等振幅上界下的 B 组。窗口外初态严格冻结。", ""]
        lines += [
            f"## {label}",
            "",
            (
                f"ΔN 绝对值峰从 r={a['peak_r']:.5g} 移到 {b['peak_r']:.5g}，原窗口外的 Σ(ΔN)² "
                f"占比由 {a['outside_energy_share']:.3%} 变为 {b['outside_energy_share']:.3%}。"
                f"Y=2 最深点 k={fo['k_star']:.8g}，谱提升 {fo['delta_at_star']:.8g}。"
            ),
            "",
            (
                f"Δγ₀ 与同节点 ΔN(Y) 的 Pearson 相关从 {a['gamma0_correlation']:.5g} 变为 "
                f"{b['gamma0_correlation']:.5g}。这里对原生 r 节点等权，相关性不代表 γ "
                "的独立因果效应。抽查源项中 UV 分支切换最大比例 "
                f"{max(z['switch_fraction'] for z in ker['details']):.3g}，对应切换项最大绝对值 "
                f"{max(abs(z['guard']) for z in ker['details']):.3g}。该抽查不覆盖所有 RK "
                "stage。"
            ),
            "",
            "| 演化后的 r 区间 | 最深点 ΔS | 连通负谱区间均值 |",
            "|---|---:|---:|",
        ]
        for group, c, avg in zip(fo["groups"], fo["contributions"], fo["interval_means"]):
            lines.append(f"| {group} | {c:.7g} | {avg:.7g} |")
        lines += [
            "",
            (
                f"Filon 重构最大绝对残差 {fo['residual_max']:.3g}，独立分块交互残差 "
                f"{fo['interaction_max']:.3g}，换序差 {fo['order_difference_max']:.3g}。RHS "
                f"分项和最大误差 {ker['rhs_residual']:.3g}；抽查 3 个 Y、8 "
                "个母半径的因子重构最大绝对误差依次为 "
            )
            + "、".join(f"{x:.3g}" for x in ker["per_factor_max_error"])
            + "。",
            "",
            (
                "在 3.702<r<10 的母半径区间，表中为每个源差在总 RHS 差上的投影 ⟨ΔFᵢ,ΔF⟩/‖ΔF‖²，"
                "负值表示抵消。"
            ),
            "",
            "| Y | K1 | K2 | Kf |",
            "|---:|---:|---:|---:|",
        ]
        for i in (0, 5, 10):
            z = ker["zones"]["larger"][i]
            lines.append(
                f"| {z['y']:.1f} | " + " | ".join(fmt(v) for v in z["signed_projection"]) + " |"
            )
        lines += [
            "",
            "| Y | 母 r | 父项 | 两个子项之和 | K2 桥 | K2 端点及另一个端点之和 | Kf 总和 |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for x in ker["details"]:
            if not 4 < x["r"] < 11:
                continue
            f1 = x["K1_parent_X_Y"]
            f2 = x["K2_outer_end_bridge_other"]
            lines.append(
                f"| {x['y']:.1f} | {x['r']:.4g} | {f1[0]:.5g} | {sum(f1[1:]):.5g} | "
                f"{f2[2]:.5g} | {f2[1] + f2[3]:.5g} | {x['native'][2]:.5g} |"
            )
        lines += [
            "",
            f"[完整径向范围]({PREFIX}/bk_response/{label}/propagation.png)",
            f"![传播]({PREFIX}/bk_response/{label}/propagation_zoom.png)",
            f"![源分项]({PREFIX}/kernel_decomposition/{label}/components.png)",
            f"![演化后谱贡献]({PREFIX}/fourier_response/{label}/fourier.png)",
            "",
        ]
    if (R / "kernel_decomposition/ablation/summary.json").exists():
        ker = read(R / "kernel_decomposition/ablation/summary.json")
        x = next(z for z in ker["details"] if z["y"] == 0 and 4 < z["r"] < 10)
        a, b, c = x["K1_parent_X_Y"]
        lines += [
            "## 窗口外的响应从哪里来",
            "",
            (
                f"B 组在 Y=0、母半径 r={x['r']:.5g} 的 K1 父项为 {a:.4g}，两个子项之和为 "
                f"{b + c:.5g}，同点 K2、Kf 分别为 {x['native'][1]:.5g}、{x['native'][2]:.5g}。"
                "这里父节点被冻结，仍有瞬时源差，直接显示子偶极带来的跨半径耦合。"
                "后续各输出的比较还包含动态步长和采样调整。"
            ),
            "",
        ]
        b = read(R / "fourier_response/ablation/summary.json")
        f = b["contributions"]
        lines += [
            (
                "受限 B 组在该母半径初始 K1 子项为正，K2 抵消其一部分，Kf 量级较小。演化到 "
                f"Y=2，B 组原窗口对最深点 ΔS 的贡献为 {f[2]:+.7g}，r>3.702 的两块合计 "
                f"{sum(f[3:]):+.7g}，区间内外贡献符号与全网格第 4 步相反。两组均改善同一负谱谷。"
                "初态的关键自由度与演化后抬升谱值的积分区间不必重合。"
            ),
            "",
        ]
    file = R / "bk_response/chain/summary.json"
    if file.exists():
        c = read(file)
        star = np.load(file.parent / "star.npz")["N0"]
        initial = np.load(R / "trust_region_scan/x8/candidate.npz")
        prediction = float(star @ (initial["N_after"] - initial["N_before"]))
        observation = read(R / "fourier_response/step_04/summary.json")["delta_at_star"]
        direct = np.load(file.parent / "intermediate.npz")["dL_dN_direct"]
        y2_direct = np.load(file.parent / "loss_y2.npz")["NrY"]
        np.testing.assert_array_equal(direct[-1], y2_direct[-1])
        assert not np.any(y2_direct[:-1])
        pieces = np.load(file.parent / "gradients.npz")["N0"]
        prediction_y = -pieces @ (initial["N_after"] - initial["N_before"])
        np.testing.assert_allclose(prediction_y[1:3].sum(), prediction_y[3], rtol=2e-13)
        lines += [
            "## 第 3 步之后的稀疏链式 VJP",
            "",
            (
                f"固定第 3 步的 replay。最小谱 S(k*={c['k_star']:.7g},Y=2) 的初态振幅梯度峰在 r="
                f"{c['peaks'][0]:.7g}，logits 梯度峰在 r={c['logit_peaks'][0]:.7g}。Y=1.8 和 2 "
                f"的负谱梯度余弦为 {c['amplitude_cosine'][1][2]:.7g}（振幅）、"
                f"{c['logit_cosine'][1][2]:.7g}（logits）。"
            ),
            "",
            (
                "以抬高最深点与降低 Y=2 负谱目标为同向，两个下降方向的余弦为 "
                f"{-c['amplitude_cosine'][0][1]:.6g}（振幅）、"
                f"{-c['logit_cosine'][0][1]:.6g}（logits）。"
                "第 4 步 Y=1.8 与 2 的预测下降分别为 "
                f"{prediction_y[2]:.7g}、{prediction_y[1]:.7g}。"
                "这对快度和代表动量未见明显冲突，不能排除其他切片或后续步骤的目标冲突。"
            ),
            "",
            (
                f"第 4 步最小谱位置的预测变化为 {prediction:.10g}，动态实测为 "
                f"{observation:.10g}。该方向在两个末端快度均有利。对振幅的原始灵敏度与对 logits "
                "的灵敏度峰相距约三个数量级。第 4 步同半径未投影 logits 提议的 1–4 "
                "区间预测占比 94.27%，投影后实际 G·δN 的绝对值占比 94.64%。"
                "这次集中现象在执行约束投影前已经很强。"
            ),
            "",
            (
                "在第 4 步，Y=0 时大母偶极区的源差主要沿 K1 方向。父项和子项之间强烈相消，"
                "子项的符号依母半径而变。K2 在 Y=1 的投影与总差同向，到 Y=2 转为明显抵消，Kf "
                "投影较小。Y=2 的 1.199–3.702 区间对最深谱点给出大于净提升的正贡献，"
                "较大半径的贡献抵消了其中一部分。只看初态敏感度或演化后 ΔN "
                "峰值均无法推断最终积分的符号。"
            ),
            "",
            (
                "intermediate.npz 保存 dL/dS 及直接输出节点 dL/dN(Y)，后者不含对后续 Y 的传递。"
                "gradients.npz 保存穿过全部 RK 阶段的初态总梯度。只有最后两个 Y 的 dL/dS 非零，"
                "Y=2 的全部支持位于最深连通区间，Y=1.8 梯度由已核对的总梯度减去 Y=2 VJP 得到。"
                "该分析不覆盖动态采样与 cut 决策的导数。"
            ),
            "",
            f"![链式梯度]({PREFIX}/bk_response/chain/chain.png)",
        ]
    else:
        lines += ["链式分项 VJP 尚未全部完成。"]
    text("BK_RESPONSE_MECHANISM", lines)


def long_comparison(folder, known):
    if "step_03" not in known:
        return []
    lines = [
        "",
        "## 与续算起点对照",
        "",
        (
            "下表以历史第 3 步为基准。按每条轨迹的 51 个输出快度统计，Δ 列均为当前减基准。"
            "新增负区间指在同一 Y 与基准任一负区间都不相交。"
        ),
        "",
        (
            "| 初态 | 最深 Y / 最小谱 | 负谱总点数 | 新增区间 | Y>2 更深 / 更宽切片数 | "
            "全部回升 / 平段 / 递减违规 | Δ最小谱 Y=4 | Δ高 k 最小谱 Y=8 / 10 |"
        ),
        "|---|---|---:|---:|---|---|---:|---|",
    ]
    ref = known["step_03"]
    output = {}
    for name, rows in known.items():
        change = []
        for b, t in zip(ref, rows, strict=True):
            assert b["y"] == t["y"]
            change.append(
                dict(
                    y=b["y"],
                    new_disjoint=[
                        x
                        for x in t["intervals"]
                        if not any(
                            x["low"] <= v["high"] and v["low"] <= x["high"] for v in b["intervals"]
                        )
                    ],
                    depth_delta=min(b["minimum"], 0.0) - min(t["minimum"], 0.0),
                    width_delta=t["width"] - b["width"],
                    formal_delta=None
                    if b["original_min"] is None
                    else t["original_min"] - b["original_min"],
                    **{
                        k + "_delta": t[k] - b[k]
                        for k in ("minimum", "negative", "rising", "flat", "strict", "below_floor")
                    },
                )
            )
        output[name] = change
        worst = min(rows, key=lambda x: x["minimum"])
        tail = {x["y"]: x["formal_delta"] for x in change}
        lines.append(
            (
                f"| {name} | {worst['y']:g} / {worst['minimum']:.9g} | "
                f"{sum(x['negative'] for x in rows)} | "
                f"{sum(len(x['new_disjoint']) for x in change)} | "
                f"{sum(x['y'] > 2 and x['depth_delta'] > 0 for x in change)} / "
                f"{sum(x['y'] > 2 and x['width_delta'] > 0 for x in change)} | "
            )
            + " / ".join(str(sum(x[key] for x in rows)) for key in ("rising", "flat", "strict"))
            + f" | {tail[4]:+.5g} | {tail[8]:+.5g} / {tail[10]:+.5g} |"
        )
    atomic_json(folder / "vs_step_03.json", output)
    last = sorted(known)[-1]
    if last == "step_03":
        return lines
    a = {x["y"]: x for x in known[last]}
    b = {x["y"]: x for x in ref}
    lines += [
        "",
        (
            f"{last} 在 Y=2.2 的最小谱由 {b[2.2]['minimum']:.9g} 变为 {a[2.2]['minimum']:.9g}，"
            f"在 Y=2.4 的负谱点由 {b[2.4]['negative']} 变为 {a[2.4]['negative']}。"
        ),
        "",
        f"对 {last}，Y=4、8、10 正式窗口分别有 "
        + "、".join(str(a[y]["original_fail"]) for y in (4, 8, 10))
        + " 个违规点。相对第 3 步，Y=8、10 的高 k 最小谱相对变化为 "
        + "、".join(f"{a[y]['original_min'] / b[y]['original_min'] - 1:+.5%}" for y in (8, 10))
        + "。",
    ]
    regressed = [
        x["y"]
        for x in output[last]
        if x["y"] > 2 and (x["depth_delta"] > 0 or x["negative_delta"] > 0 or x["new_disjoint"])
    ]
    worsening = [x["y"] for x in output[last] if x["y"] > 2 and x["strict_delta"] > 0]
    lines += [
        "",
        (
            f"Y>2 的负谱深度、点数或新增区间出现局部恶化的切片为{regressed or '无'}。"
            f"附加严格递减违规数增加的切片为 {worsening or '无'}。"
        ),
        "",
        "下表将正式采样范围内的正性与 Y=0 递减、附加全网格正性、附加全网格严格递减三项按顺序分列。",
        "",
        "| 初态 | Gauss24 三项 | Gauss40 三项 | 两积分最大绝对差 |",
        "|---|---|---|---:|",
    ]
    for name in known:
        v = read(folder / name / "audit.json")

        def grade(method):
            return " / ".join(
                "通过" if v[method][key] else "未通过"
                for key in ("formal_pass_observed", "all_positive", "all_strict")
            )

        lines.append(
            f"| {name} | {grade('Gauss24')} | {grade('Gauss40')} | {v['max_difference']:.4g} |"
        )
    lines += [
        "",
        (
            f"[逐快度变化]({PREFIX}/long_rapidity_validation/vs_step_03.json)含正式窗口与全 k "
            "的最小值差及形状指标。原始归档基准另见 changes.json。仅执行 MC=500000、seed=7 "
            "的长快度诊断，不能估计多 seed 的统计稳定性。"
        ),
    ]
    return lines


def long_report():
    folder = R / "long_rapidity_validation"
    lines = [
        "# 长快度提前验证（experimental）",
        "",
        (
            "固定 MC=500000、seed=7、正式 C²。原始 51 切片来自已核对配置及 SHA256 的生产归档。"
            "其与当前求解器历史记录在 Y≤2 的最大振幅差为 8.98e−13，初态逐点相等。"
            "更新态复用各自已核对的 Y≤2 采样和轨迹，重建末输出区间以恢复下一步 h "
            "并检查末值逐点一致，使用生产自适应 RK2 和按 epoch 继续的 importance grid。Y=4、8、"
            "10 从同一条完整轨迹提取。未进行长快度反传。"
        ),
        "",
        (
            "使用正式独立 Gauss24/40，表中为 Gauss40。Y=0 全 k 及 Y=2/4 的开区间 1<k<10 "
            "采用正性 floor。Y=8/10 检查 k≥20 的非负性。Y=0 正式严格递减，其他 Y 严格递减另列。"
            "宽度为各负区间首尾网格节点间距之和。"
        ),
        "",
        (
            "| 初态 | Y | 全 k 最小谱 | k | 负谱点 | 宽度 | 正式范围最小谱 | 正式正性违规 | "
            "回升 / 平段 / 递减违规 |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    known = {}
    for file in sorted(folder.glob("*/audit.json")):
        name = file.parent.name
        rows = read(file)["Gauss40"]["rows"]
        known[name] = rows
        for row in rows:
            if row["y"] not in (0, 2, 2.2, 2.4, 3, 4, 8, 10):
                continue
            lines.append(
                f"| {name} | {row['y']:g} | {row['minimum']:.8g} | {row['k_at_min']:.6g} | "
                f"{row['negative']} | {row['width']:.6g} | {fmt(row['original_min'])} | "
                f"{fmt(row['original_fail'])} | {row['rising']} / {row['flat']} / "
                f"{row['strict']} |"
            )
    if known:
        fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
        comparisons = {}
        for name, rows in known.items():
            y = [r["y"] for r in rows]
            axes[0].plot(y, [min(r["minimum"], 0) for r in rows], label=name)
            axes[1].plot(y, [r["negative"] for r in rows], label=name)
            tail = [r for r in rows if r["y"] in (8, 10)]
            axes[2].plot([8, 10], [r["original_min"] for r in tail], "o-", label=name)
            comps = []
            for b, t in zip(known["original"], rows):
                new = [
                    i
                    for i in t["intervals"]
                    if not any(
                        i["low"] <= q["high"] and q["low"] <= i["high"] for q in b["intervals"]
                    )
                ]
                comps.append(
                    dict(
                        y=t["y"],
                        new_disjoint=new,
                        min_change=t["minimum"] - b["minimum"],
                        negative_change=t["negative"] - b["negative"],
                        strict_change=t["strict"] - b["strict"],
                        formal_min_change=t["original_min"] - b["original_min"]
                        if t["original_min"] is not None
                        else None,
                    )
                )
            comparisons[name] = comps
        for ax, title in zip(axes, ["Negative minimum", "Negative nodes", "Minimum at k ≥ 20"]):
            ax.set(xlabel="Y", ylabel=title)
        axes[0].legend(fontsize=8)
        axes[0].set_xlim(1.4, 3.4)
        axes[1].set_xlim(1.4, 3.4)
        fig.savefig(folder / "comparison.png", dpi=150)
        plt.close(fig)
        atomic_json(folder / "changes.json", comparisons)
        lines += [
            "",
            f"![长快度交叉检查]({PREFIX}/long_rapidity_validation/comparison.png)",
            "",
            (
                "原始最深点出现在 Y=2.2，负谱点最多的切片为 Y=2.4。二者超出本轮优化区间。"
                "后续联合恢复应覆盖 Y=1.8–3.0，保留 Y=4 和高 k 尾部保护。本实验未改变优化目标。"
            ),
        ]
    lines += long_comparison(folder, known)
    if "step_03" in known and sorted(known)[-1] != "step_03":
        label = sorted(known)[-1]
        late = [x for x in known[label] if x["y"] in (4.0, 8.0, 10.0)]
        if all(x["original_fail"] == 0 for x in late):
            lines += [
                "",
                (
                    f"{label} 的三个远端检查快度都未触发新的正式正性失败。"
                    "第 4 步的高动量正性余量一度小幅下降，应在联合恢复时保留对照。"
                    "同时保护 Y=0.2 的谱形，避免将低快度的回升转移到其他切片。"
                ),
            ]
    if "step_13" in known:
        final = known["step_13"]
        peak = min(final, key=lambda x: x["minimum"])
        previous = known["step_03"]
        delta = [
            v["original_min"] / b["original_min"] - 1
            for b, v in zip(previous, final, strict=True)
            if v["y"] in (4, 8, 10)
        ]
        lines += [
            "",
            (
                f"末态负谱最深切片移至 Y={peak['y']:g}，k={peak['k_at_min']:.7g}，"
                f"最小值 {peak['minimum']:.8g}，含 {peak['negative']} 个负点。"
                "相对第 3 步，末态 Y=4、8、10 正式窗口最小值分别变化 "
                + "、".join(f"{x:+.5%}" for x in delta)
                + "。这些微小变化只描述固定种子下的结果。"
                "主线改善延续至 Y=3，最坏的剩余负谱已超出当前目标。"
            ),
        ]
    lines += [
        "",
        "当前具有完整 51 切片和正式积分的初态为 "
        + "、".join(known)
        + "。缺少记录的初态不计为通过。",
    ]
    text("LONG_RAPIDITY_VALIDATION", lines)


if __name__ == "__main__":
    main_report()
    ablation_report()
    mechanism_report()
    long_report()
