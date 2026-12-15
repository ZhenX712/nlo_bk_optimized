"""Report measured Phase4 continuation without numerical evaluations."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from continue_phase2_spectral_training import OUTPUT
from report_phase2_spectral_restoration import signed_zoom
from report_phase4_joint_scalars import plot


def load(path):
    return json.loads(path.read_text())


def prediction_text(value):
    return "未预测（C2/初态组合）" if value is None else f"{value:.7g}"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identical(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(identical(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(identical(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def verify_archives(root, meta, history, grads):
    """CPU-only checkpoint completeness; pack already-computed matching gradients."""
    source = torch.load(
        root / f"source_iteration{meta['source_iteration']}.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert digest(Path(meta["source"])) == meta["source_sha256"]
    checked = root / "checkpoint_verification.json"
    if checked.exists():
        records = load(checked)
        assert all(digest(Path(r["checkpoint"])) == r["after_sha256"] for r in records)
        for row in records:
            state = torch.load(row["checkpoint"], map_location="cpu", weights_only=False)
            expected = dict(source["config"])
            row_limits = row.get(
                "fit_limits", {"NC": source["config"]["constraints"]["NC_chi2_limit"]}
            )
            expected["constraints"] = dict(
                source["config"]["constraints"], NC_chi2_limit=row_limits["NC"]
            )
            assert identical(state["config"], expected)
            row["only_NC_config_changed"] = True
        checked.write_text(json.dumps(records, indent=2) + "\n")
        return records
    records = []
    primals = {}
    paths = [root / "last.pt", *sorted((root / "checkpoints").glob("*.pt"))]
    paths += [
        p for p in (root / "final.pt", root / "failed_high_budget_candidate.pt") if p.exists()
    ]
    for path in paths:
        state = torch.load(path, map_location="cpu", weights_only=False)
        point = (state["iteration"], state["C2"], state["sigma0"])
        if point in primals:
            assert identical(state["joint_state"], primals[point])
        else:
            primals[point] = state["joint_state"]
        assert identical(state["original_optimizers"], source["original_optimizers"])
        assert identical(state["original_feasible_lbfgs"], source["original_feasible_lbfgs"])
        assert identical(state["calibration"], source["calibration"])
        assert torch.equal(state["r"], source["r"]) and torch.equal(state["k"], source["k"])
        if not load(root / "status.json").get("C2_search_blocks", 0):
            assert state["C2"] == source["C2"]
        limits = meta.get("fit_limits", dict(NC=2.0, charm=3.0, total=2.2999))
        assert state["config"]["constraints"]["NC_chi2_limit"] == limits["NC"]
        assert state["config"]["constraints"]["charm_chi2_limit"] == limits["charm"]
        expected_config = dict(source["config"])
        expected_config["constraints"] = dict(
            source["config"]["constraints"], NC_chi2_limit=limits["NC"]
        )
        assert identical(state["config"], expected_config)
        audit = state["original_initial_audit"]
        assert audit["passed"] and audit["chi2_cap_pass"]
        assert audit["NC"] <= limits["NC"] and audit["charm"] <= limits["charm"]
        assert audit["original_loss"] <= limits["total"]
        assert not state["config"]["constraints"]["log_curvature"]["enabled"]
        archive = Path(state["primary_archive"])
        entry = load(archive / "decision.json")
        data = np.load(archive / "state.npz")
        full = np.load(archive / "full_spectra.npz")
        assert float(data["C2"]) == state["C2"]
        for name in ("c2", "sigma0"):
            bounds = state["joint_state"][name + "_range"]
            actual = state["C2" if name == "c2" else "sigma0"]
            assert float(bounds[0]) <= actual <= float(bounds[1])
        assert np.array_equal(state["N0"].numpy(), data["N0"])
        assert np.array_equal(state["trajectory_N"].numpy(), data["NrY"])
        assert np.array_equal(state["spectra"].numpy(), full["spectrum"])
        assert state["N0"].dtype == state["spectra"].dtype == torch.float64
        assert state["trajectory_N"].dtype == torch.float64
        assert state["spectra"].shape == (6, 8002)
        assert torch.equal(state["spectra_y"], torch.arange(0, 11, 2, dtype=torch.float64))
        assert Path(state["primary_replay_path"]).exists()
        matching = [
            g
            for g in grads
            if g["gradient_iteration"] == state["iteration"] and g["timing"]["C2"] == state["C2"]
        ]
        before_sha = digest(path)
        backup = root / "metadata_backups" / path.relative_to(root)
        backup.parent.mkdir(parents=True, exist_ok=True)
        if backup.exists():
            raise FileExistsError("Preserve checkpoint archival enrichment")
        shutil.copy2(path, backup)
        radius_corrected = state["controller"]["last_trust_radius"] != entry["trust_radius"]
        state["controller"]["last_trust_radius"] = entry["trust_radius"]
        state["spectral_constraint_config"] = source["spectral_constraint_config"]
        state["experiment"] = root.name
        if matching:
            point = matching[-1]
            g = np.load(point["gradient_file"])
            assert point["timing"]["C2"] == state["C2"]
            names = ["amplitude_network." + name for name in g["parameter_names"]]
            count = sum(state["joint_state"][name].numel() for name in names)
            assert count == 15914
            assert g["spectral"].shape == (count,)
            assert all(
                np.isfinite(g[key]).all() for key in ("spectral", "original", "N0_BK_and_Filon")
            )
            for name in names:
                assert state["joint_state"][name].dtype == torch.float64
                assert torch.equal(state["joint_state"][name], state["model_state"][name])
            state.update(
                spectral_gradient=torch.from_numpy(g["spectral"].copy()),
                original_gradient=torch.from_numpy(g["original"].copy()),
                N0_gradient=torch.from_numpy(g["N0_BK_and_Filon"].copy()),
                gradient_reference=point,
                gradient_note="Existing matched final-point gradient; no archival backward",
            )
        torch.save(state, path)
        records.append(
            dict(
                checkpoint=str(path),
                before_sha256=before_sha,
                after_sha256=digest(path),
                iteration=state["iteration"],
                archived_optimizer_states_exact=True,
                forward_tensors_exact=True,
                C2_exact=state["C2"] == source["C2"],
                actual_C2=state["C2"],
                fit_limits=limits,
                all_three_fit_caps_pass=True,
                only_NC_config_changed=True,
                calibration_exact=True,
                no_extra_curvature=True,
                actual_last_radius=entry["trust_radius"],
                matching_gradient_packed=bool(matching),
                extra_forward=0,
                extra_backward=0,
                last_radius_metadata_corrected=radius_corrected,
                metadata_enrichment="Verified metadata; pack existing matched gradient",
            )
        )
    (root / "checkpoint_verification.json").write_text(json.dumps(records, indent=2) + "\n")
    return records


def report(root):
    status = load(root / "status.json")
    assert status["status"] == "complete_experimental"
    meta = load(root / "input_provenance.json")
    history = load(root / "history.json") if (root / "history.json").exists() else []
    trials = load(root / "trials.json") if (root / "trials.json").exists() else []
    grads = load(root / "gradient_records.json")
    verified = verify_archives(root, meta, history, grads)
    final_gradient = any(
        r["iteration"] == status["iteration"] and r["matching_gradient_packed"] for r in verified
    )
    initial = load(root / "initial_audit.json")
    before, after, high = status["initial_metrics"], status["final_metrics"], status["high"]
    states = [before] + [r["after"] for r in history]
    iteration0 = meta["source_iteration"]
    limits = meta.get("fit_limits", dict(NC=2.0, charm=3.0, total=2.2999))
    x = np.arange(iteration0, iteration0 + 1 + len(history))
    fit = [initial["original_loss"]] + [r["original_after"] for r in history]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), layout="constrained")
    axes[0].plot(x, fit, "o-", color="#2563eb", label="Original frozen-DIS loss")
    ax2 = axes[0].twinx()
    ax2.plot(x, [v["total_loss"] for v in states], "s-", color="#dc2626", label="BK loss")
    axes[0].set_ylabel("Original loss", color="#2563eb")
    ax2.set_ylabel("BK combined spectral loss", color="#dc2626")
    for name, label in (("positivity_loss", "Positivity"), ("monotonicity_loss", "Strict")):
        axes[1].plot(x, [v[name] for v in states], "o-", label=label)
    axes[1].plot(
        x,
        [v["total_loss"] - v["positivity_loss"] - v["monotonicity_loss"] for v in states],
        "o-",
        label="Ordering (combined)",
    )
    for key in ("0_2", "2_4", "0_4"):
        axes[2].plot(x, [v["ordering"][key]["loss"] for v in states], "o-", label=key)
    for ax in axes:
        ax.set_xlabel("Accepted checkpoint iteration")
        ax.grid(alpha=0.2)
    axes[1].legend()
    axes[2].legend()
    axes[1].set_ylabel("Fixed-calibration combined component")
    axes[2].set_ylabel("Raw focused + window mean-square ordering loss")
    fig.savefig(root / "loss_convergence.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for ax, key, limit in zip(
        axes,
        ("NC", "charm", "original_loss"),
        (limits["NC"], limits["charm"], limits["total"]),
        strict=True,
    ):
        vals = [initial[key]] + [r["initial"][key] for r in history]
        ax.plot(x, vals, "o-")
        ax.axhline(limit, color="#dc2626", ls="--", label=f"Hard limit {limit:g}")
        ax.set(xlabel="Accepted checkpoint iteration", ylabel=key)
        ax.grid(alpha=0.2)
        ax.legend()
    fig.savefig(root / "fit_constraints.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    c_values = [meta["initial_C2"]] + [r["coupling_binding"]["evaluated_c2"] for r in history]
    sigma_values = [meta["initial_sigma0"]] + [
        np.exp(r["sigma_profile"]["chosen_log_sigma0"]) for r in history
    ]
    for ax, values, label in zip(axes, (c_values, sigma_values), ("C2", "sigma0"), strict=True):
        ax.plot(x, values, "o-")
        ax.set(xlabel="Accepted checkpoint iteration", ylabel=label)
        ax.grid(alpha=0.2)
    fig.savefig(root / "scalar_evolution.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for i, y in enumerate((0, 2, 4, 6, 8, 10)):
        for ax, key in zip(axes, ("per_positivity", "per_monotonicity"), strict=True):
            ax.plot(x, [v[key][i] for v in states], label=f"Y={y}")
    for ax, title in zip(
        axes, ("Raw positivity focused loss", "Raw strict focused loss"), strict=True
    ):
        ax.set(xlabel="Accepted checkpoint iteration", ylabel=title, yscale="symlog")
        ax.grid(alpha=0.2)
        ax.legend(ncol=2)
    fig.savefig(root / "per_rapidity_loss_convergence.png", dpi=160)
    plt.close(fig)
    b = np.load(root / "start/full_spectra.npz")
    a = np.load(Path(status["final_low_archive"]) / "full_spectra.npz")
    comparisons = [(100000, before, after)]
    spectra = [(100000, b, a)]
    if high["executed"]:
        comparisons.append((500000, high["before"], high["after"]))
        spectra.append(
            (
                500000,
                np.load(Path(meta["source_high_archive"]) / "full_spectra.npz"),
                np.load(root / "final_500000/full_spectra.npz"),
            )
        )
    for mc, b, a in spectra:
        plot(
            root,
            b["spectrum"],
            a["spectrum"],
            b["k"],
            mc,
            "Continued final",
            f"Iteration{iteration0}",
        )
        signed_zoom(root, b["spectrum"], a["spectrum"], b["k"], mc)
    lines = [
        f"# Phase4 iteration{iteration0} 连续优化（experimental）",
        "",
        f"起点：{meta['source_commit']}；`{meta['source']}`，SHA256 `{meta['source_sha256']}`。",
        "完整恢复15914个网络参数、标量、静态Loss尺度及reduced-QP控制状态。"
        "当前优化器是无动量的stateless reduced-QP；原L-BFGS状态原样归档，未冒充当前状态。",
        f"C2={meta['initial_C2']:.16g}→{status['C2']:.16g}；sigma0在原[80,120]范围有界优化："
        f"{meta['initial_sigma0']:.12g}→{status['sigma0']:.12g}。",
        "",
        f"实际有效更新 **{len(history)}/{status['requested_updates']}**，最终iteration"
        f"{status['iteration']}；停止原因：`{status['stop']}`。",
        (
            "本轮完成首批更新预算；末段仍有实际下降，未判定收敛或不存在可行下降方向。"
            if len(history) == status["requested_updates"]
            else "未完成请求次数，具体失败与局部阻塞保留如下。"
        ),
        f"原训练Loss **{fit[0]:.12g}→{fit[-1]:.12g}**；真实BK联合谱Loss "
        f"**{before['total_loss']:.12g}→{after['total_loss']:.12g}**"
        f"（下降{1 - after['total_loss'] / before['total_loss']:.3%}）。",
        "",
        "## 保持的定义与条件",
        "",
        "FP64、571径向节点、8002动量节点、MC100000/seed7、Ymax10、stage_cache及"
        "exact-zero skipping不变。原floor=1e-12、严格递减margin=1e-4、归一化、"
        "max+Top32、静态校准及排序窗口[2,11]的0→2/2→4/0→4零margin均不变。"
        "Y0正性与严格递减仍保护；其他已满足排序受保护。",
        "原训练Loss上限2.2999、源NC/charm质量、gamma上界/非增、small-r、"
        "初态单调及输入域继续审计。未重新加入Phase3额外谱对数曲率，未添加平滑Loss。",
        f"两Loss方向有冲突但仍通过已有拟合保护的有效步骤数：{status['fitting_conflict_steps']}。",
        f"本轮拟合硬上限：NC≤{limits['NC']}、charm≤{limits['charm']}、总Loss≤{limits['total']}。"
        f"三个上限显式加入QP：{meta.get('explicit_three_fit_QP', False)}。"
        + (
            "沿用来源checkpoint的拟合上限，未进一步放宽；历史结果不变。"
            if meta.get("prior_fit_limits") == limits
            else "仅按授权调整NC；历史验收结果保持原样，不追溯改为通过。"
        ),
        "",
        "## 每次有效更新",
        "",
        "|iteration|原训练Loss|BK联合Loss|正性Loss|严格递减Loss|三个排序合计|"
        "参数步长|梯度范数|预测下降|实际下降|C2|sigma0|NC|charm|",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in history:
        m = r["after"]
        order = m["total_loss"] - m["positivity_loss"] - m["monotonicity_loss"]
        sigma = np.exp(r["sigma_profile"]["chosen_log_sigma0"])
        lines.append(
            f"|{r['iteration']}|{r['original_after']:.10g}|{m['total_loss']:.10g}|"
            f"{m['positivity_loss']:.8g}|{m['monotonicity_loss']:.8g}|{order:.8g}|"
            f"{r['actual_parameter_norm']:.7g}|{r['gradient_norm']:.7g}|"
            f"{prediction_text(r['predicted_decrease'])}|{r['actual_decrease']:.7g}|"
            f"{r['coupling_binding']['evaluated_c2']:.12g}|{sigma:.10g}|"
            f"{r['initial']['NC']:.10g}|{r['initial']['charm']:.10g}|"
        )
    lines += [
        "",
        "逐次三个排序项、各快度完整指标、gamma/初态审计、QP活跃行数与实际耗时见"
        "`history.json`；全部失败与拒绝见`trials.json`，未删历史记录。",
        "",
        "## 最终真实谱指标",
        "",
        "|MC|Y|负谱前→后|floor前→后|回升前→后|严格递减违规前→后|平段前→后|",
        "|---:|---:|---|---|---|---|---|",
    ]
    for mc, b, a in comparisons:
        for i, y in enumerate((0, 2, 4, 6, 8, 10)):
            cols = [
                f"{b[key][i]}→{a[key][i]}"
                for key in (
                    "negative_count",
                    "floor_violations",
                    "rising_intervals",
                    "strict_violations",
                    "flat_intervals",
                )
            ]
            lines.append(f"|{mc}|{y}|" + "|".join(cols) + "|")
    lines += ["", "|MC|排序|Loss前→后|违规点前→后|log-k宽度前→后|", "|---:|---|---|---|---|"]
    for mc, b, a in comparisons:
        for key in ("0_2", "2_4", "0_4", "0_6", "0_8", "0_10"):
            u, v = b["ordering"][key], a["ordering"][key]
            lines.append(
                f"|{mc}|{key}|{u['loss']:.8g}→{v['loss']:.8g}|"
                f"{u['violations']}→{v['violations']}|"
                f"{u['violation_width_logk']:.8g}→{v['violation_width_logk']:.8g}|"
            )
    rejected = [r for r in trials if r["reasons"]]
    lines += ["", "## 计算、拒绝及恢复", ""]
    for r in rejected:
        lines.append(f"- update{r['update']}/attempt{r['attempt']}：{', '.join(r['reasons'])}。")
    if rejected:
        lines += [
            "",
            f"|更新/候选|半径|原训练Loss|NC（≤{limits['NC']}）|charm（≤3）|初态gamma/谱/域|运行BK|",
            "|---|---:|---:|---:|---:|---|---|",
        ]
        for r in rejected:
            q = r["initial"]
            initial_ok = (
                q["structure"]["gamma_conditions_pass"]
                and q["input_domain"]["passed"]
                and max(q["phase2_hard_residual_max"].values()) <= 0
                and max(q["phase3_additional_residual_max"].values()) <= 0
            )
            lines.append(
                f"|{r['update']}/{r['attempt']}|{r['trust_radius']:.8g}|"
                f"{q['original_loss']:.12g}|{q['NC']:.12g}|{q['charm']:.12g}|"
                f"{initial_ok}|{r['BK_forward']}|"
            )
        lines += [
            "",
            "具体拒绝原因以上表和完整decision为准；局部候选失败不证明全局不存在可行方向。"
            "没有为完成次数而放宽其余阈值或重设优化器。",
        ]
    if meta.get("explicit_three_fit_QP") and rejected:
        tail_update = max(r["update"] for r in rejected)
        blocked = [
            r
            for r in rejected
            if r["update"] == tail_update and r.get("kind", "spectral_QP") == "spectral_QP"
        ]
        lines += [
            "",
            "## 历史拒绝搜索块的拟合余量",
            "",
            "|候选|QP活跃行|总Loss线性预测|总Loss实际值|实际超上限|谱目标预测下降|",
            "|---:|---:|---:|---:|---:|---:|",
        ]
        for r in blocked:
            prediction = r["original_before"] - r["predicted_original_decrease"]
            lines.append(
                f"|{r['attempt']}|{r['active_rows']}|{prediction:.15g}|"
                f"{r['original_after']:.15g}|{r['original_after'] - limits['total']:.9g}|"
                f"{r['predicted_decrease']:.9g}|"
            )
        lines += [
            "",
            "以上只复用已执行的廉价预检和QP记录。线性方向有预测下降，实际拟合仍可超限；"
            "没有把这种局部非线性阻塞解释为全局物理不可行，也没有放宽总Loss或gamma条件。",
        ]
        scalar_path = root / "C2_after_stall/records.json"
        if scalar_path.exists():
            scalars = load(scalar_path)
            lines += [
                "",
                "|C2增量Δlog(C2)|实际C2|原训练Loss|NC|charm|真实BK forward|结果|",
                "|---:|---:|---:|---:|---:|---|---|",
            ]
            for r in scalars:
                q = r["initial"]
                lines.append(
                    f"|{r['delta_log_c2']:.9g}|{r['C2']:.15g}|{q['original_loss']:.15g}|"
                    f"{q['NC']:.12g}|{q['charm']:.12g}|{r['BK_forward']}|"
                    f"{r['status']}: {', '.join(r['reasons'])}|"
                )
            lines += [
                "",
                "C2仅执行已有三候选局部增大搜索，没有解析C2梯度或大范围扫描；"
                "本轮结果不证明C2已达到局部最优。",
            ]
    backward_seconds = sum(r["timing"]["backward_seconds"] for r in grads)
    if meta.get("fit_safety_margins"):
        probes = load(root / "update_01/fit_margin_probes/cheap_probes.json")
        lines += [
            "",
            "## 内部拟合余量与实际恢复",
            "",
            "正式总拟合上限仍为2.2999；内部余量只用于QP搜索，不改变Loss或验收。"
            "每档余量只求一次方向，其后沿原方向做fraction-to-boundary，不重解贴边QP。",
            "",
            "|QP余量|QP上限|实际拟合Loss|预测BK下降|廉价结果|",
            "|---:|---:|---:|---:|---|",
        ]
        for r in probes["records"]:
            if r["fraction_to_boundary"] == 1:
                lines.append(
                    f"|{r['fit_safety_margin']:g}|{r['QP_total_cap']:.12g}|"
                    f"{r['initial']['original_loss']:.15g}|{r['predicted_decrease']:.9g}|"
                    f"{', '.join(r['reasons']) or '通过'}|"
                )
        recoveries = sorted(root.glob("update_*/fit_recovery/cheap_recovery.json"))
        lines += [
            "",
            f"廉价拟合恢复块数：{len(recoveries)}。中间状态仅为provisional；"
            "实际组合必须经过当前真实BK及全部谱/拟合保护。C2候选含正、负增量，未用C2解析梯度。",
            "",
            "|恢复块|原拟合Loss|最佳廉价拟合Loss|恢复量|实际接受组合|",
            "|---|---:|---:|---:|---|",
        ]
        for p in recoveries:
            data = load(p)
            valid = [
                r
                for r in data["records"]
                if r["kind"] == "cheap_fit_restoration" and not r["reasons"]
            ]
            best = min(
                (r["initial"]["original_loss"] for r in valid), default=data["source_fit_loss"]
            )
            folder = p.parent.parent.name
            accepted = [
                r
                for r in history
                if Path(r["path"]).parent.name == folder
                and r.get("kind") == "joint_fit_restoration"
            ]
            lines.append(
                f"|{folder}|{data['source_fit_loss']:.12g}|{best:.12g}|"
                f"{data['source_fit_loss'] - best:.8g}|"
                f"{', '.join(str(r['iteration']) for r in accepted) or '无；保留拒绝记录'}|"
            )
        lines += [
            "",
            "组合C2发生改变时不使用旧C2的BK梯度预测整个组合下降；表中的未预测项"
            "仅按真实动态forward实测接受。新接受图复用于对应新参数点的下一次backward。",
        ]
    lines += [
        "",
        f"主预算真实forward：当前起点{status['initial_gradient_forward']}次＋"
        f"网络/联合候选{status['BK_candidate_forwards']}次＋"
        f"单独C2搜索{status.get('C2_search_forwards', 0)}次；"
        f"合并native backward {status['native_backwards']}次（每个梯度点一次）；"
        f"最终500000复核{status['final_high_forwards']}次。",
        f"native backward总计{backward_seconds:.3f}s；总耗时{status['total_seconds']:.3f}s；"
        f"记录的最大峰值显存{max(r['timing']['peak_gpu_bytes'] for r in grads) / 2**30:.3f}GiB。",
        "每次接受计算图复用于下一梯度点；没有为归档再执行backward。"
        f"最终点已有匹配梯度：{final_gradient}；仅打包相同iteration已计算的梯度，"
        "不把前一点梯度标为最终点梯度。完整梯度/运行时间见`gradient_records.json`与对应NPZ。",
        f"最终500000改善/保护判据：{high['passed']}，原因：{high.get('reasons', [])}。"
        f"before复用iteration{iteration0}完全相同预算和seed的轨迹；没有额外高预算扫描。",
        "按每5次有效更新保存完整checkpoint，`last.pt`每次更新；"
        "`final.pt`仅在最终高预算保护通过时产生。checkpoint保留原优化器归档、"
        "reduced-QP控制状态、完整轨迹/谱及replay路径。",
        f"本批保存每5次更新里程碑{len(list((root / 'checkpoints').glob('*.pt')))}份。"
        "CPU归档复核见`checkpoint_verification.json`；仅打包已有匹配梯度与恢复元数据，"
        "原checkpoint留备份，实际控制和数值结果均未改变。",
        f"初始梯度直接复用：{meta.get('reused_checkpoint_gradient', False)}；"
        "核验网络、N0、C2、网格、静态校准和谱Loss定义，不因拟合上限改变重算BK梯度。",
        f"C2/拟合恢复搜索块数：{status.get('C2_search_blocks', 0)}；"
        "详见实际存在的`fit_recovery/cheap_recovery.json`或"
        "`C2_after_stall/records.json`。未用C2解析梯度更新。",
        "",
        "```bash",
        "PYTHONPATH=src:.testdeps:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \\",
        "TORCH_CUDA_ARCH_LIST=12.0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \\",
        "/home/a/xie/nlo-bk/nlo_bk_cluster_clean/.venv/bin/python -u \\",
        "  scripts/continue_phase2_spectral_training.py "
        f"--updates {status['requested_updates']} \\",
        f"  --checkpoint {meta['source']} --output {root} \\",
        f"  --source-commit {meta['source_commit']} --nc-limit {limits['NC']} \\",
        "  --explicit-fit-qp --reuse-checkpoint-gradient --c2-on-stall",
        "```",
        "",
        "新建实验需换用空输出目录。本次首段与恢复段的实际代码分别保存在"
        "`executed_driver.py`/`executed_fit_safety.py`和`*_resume_01.py`；"
        "上方为当前代码的调用形式，分段搜索优先级差异已在快照与恢复记录中保留。",
        "",
        "## 限制",
        "",
        "仍存在的负谱、回升及排序违规如上表，未宣称全谱通过。原训练Loss来自原冻结DIS模型，"
        "不是新计算真实HERA chi2。本轮无HERA重拟合、径向分析、核分解、"
        "历史梯度全量验收或新平滑项。生产物理核、UV cut、积分、正式阈值和"
        "历史acceptance_gate均未更改，历史严格梯度验收仍未通过。",
        "",
    ]
    resume_file = root / "resumes.json"
    if resume_file.exists():
        resumes = load(resume_file)
        joint_forwards = sum(
            r["BK_forward"] and r.get("kind") == "joint_fit_restoration" for r in trials
        )
        note = (
            f"\n管理性暂停/恢复{len(resumes)}次，详见`operator_interruption_01.json`、"
            "`operator_interruption_01.txt`及`resumes.json`。在完整checkpoint和梯度保存后、"
            "新forward开始前暂停；恢复直接核验并复用已有梯度，没有重算该点BK。"
            "随后按本轮已有策略提前处理预测下降很小的方向，C2先尝试此前实际成功的一侧，"
            "另一侧仍可用。Loss、阈值、方向计算和已有保护均未改变。\n"
            f"上述网络/联合候选forward中，联合候选占{joint_forwards}次，未重复计数。\n"
        )
        lines.insert(lines.index("## 限制"), note)
    (root / "RUN_REPORT.md").write_text("\n".join(lines))
    if meta.get("fit_safety_margins"):
        text = (root / "RUN_REPORT.md").read_text()
        margins = " ".join(str(m) for m in meta["fit_safety_margins"])
        text = text.replace("--c2-on-stall", f"--fit-safety-margins {margins} --fit-recovery")
        (root / "RUN_REPORT.md").write_text(text)
    target = Path(__file__).resolve().parents[1] / "results" / root.name
    target.mkdir(parents=True, exist_ok=True)
    for f in root.rglob("*"):
        if f.is_file() and f.suffix in {".json", ".npz", ".png", ".log", ".txt", ".md", ".py"}:
            p = target / f.relative_to(root)
            p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, p)
    manifest = {}
    for f in sorted(root.rglob("*")):
        if f.is_file() and f.name != "artifact_manifest.json":
            with f.open("rb") as stream:
                manifest[str(f.relative_to(root))] = dict(
                    bytes=f.stat().st_size, sha256=hashlib.file_digest(stream, "sha256").hexdigest()
                )
    for p in (root, target):
        (p / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(target / "RUN_REPORT.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    report(parser.parse_args().output)
