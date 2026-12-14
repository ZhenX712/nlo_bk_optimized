"""Summarize the actual independent phase2 six-rapidity experiment."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from phase2_spectral_restoration import OUTPUT
from report_phase4_joint_scalars import plot


def load(path):
    return json.loads(path.read_text())


def signed_zoom(root, before, after, k, budget):
    """The new phase2 Y2/Y4 spectra are negative in this window; preserve signs."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, window in zip(axes, ((2, 5), (5, 11)), strict=True):
        mask = (k >= window[0]) & (k <= window[1])
        for i, color, y in ((0, "#111827", 0), (1, "#2563eb", 2), (2, "#dc2626", 4)):
            ax.plot(k[mask], before[i, mask], "--", color=color, label=f"Y={y} before")
            ax.plot(k[mask], after[i, mask], color=color, label=f"Y={y} after")
        ax.set(xlim=window, xlabel="k [GeV]", ylabel="Signed S(k,Y)")
        if min(before[:3, mask].min(), after[:3, mask].min()) < 0:
            ax.set_yscale("symlog", linthresh=1e-8)
            ax.axhline(0, color="gray", lw=0.6)
        else:
            ax.set_yscale("log")
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8, ncol=2)
    fig.savefig(root / f"Y0_Y2_Y4_zoom_{budget}.png", dpi=170)
    plt.close(fig)


def run(root):
    status = load(root / "training_status.json")
    assert status["status"] == "complete_experimental"
    meta = load(root / "input_provenance.json")
    history = (
        load(root / "training_history.json") if (root / "training_history.json").exists() else []
    )
    trials = load(root / "training_trials.json") if (root / "training_trials.json").exists() else []
    legacy = root / "baseline_no_extra_curvature/correction.json"
    if legacy.exists():
        correction = load(legacy)
        baseline = load(root / "baseline_no_extra_curvature/objectives.json")
    else:
        baseline = load(root / "baseline/objectives.json")
        correction = dict(
            old_loss=baseline["total_loss"],
            new_loss=baseline["total_loss"],
            removed_gradient_norm=0.0,
            corrected_gradient_norm=load(root / "baseline/backward.json")["spectral_norm"],
        )
    final = status["final"]
    high = status["high"]
    backward_files = [
        root / "baseline/backward.json",
        *sorted(root.glob("update_*/gradient/backward.json")),
    ]
    backwards = [load(p) for p in backward_files]
    lines = [
        "# Experimental Phase4 from the phase2 network",
        "",
        "新起点为phase2/last.pt，iteration28；last与best的网络完全相同。"
        "不是历史iteration27的续跑。全部15914个网络参数和原初态结构保留，"
        "源checkpoint、原优化器及L-BFGS状态均独立封存。",
        "",
        f"源C2={meta['initial']['C2']:.15g}；源sigma0={meta['initial']['sigma0']:.15g}。"
        "本批固定C2，sigma0在原范围内按原训练模型有界优化。原训练Loss上限继续为2.2999。",
        "",
        "## 用户确认的条件",
        "",
        "Y=0/2/4/6/8/10全部计算原正性及严格递减残差，floor=1e-12、margin=1e-4、"
        "原动量归一化和max+Top32 focused penalty保持。每个目标分量按固定起点尺度平衡，"
        "不修改物理残差或正式阈值。",
        "排序仅训练0→2、2→4、0→4，窗口[2,11] GeV、零margin；"
        "其余排序审计，已满足项受保护。窗口外保留自然交叉。",
        "",
        "**按用户最新指示，phase3额外曲率条件已从Loss、QP及候选拒绝判据中移除。**"
        "当前不要求全局log-concavity。gamma上界/非增、small-r、初态单调性、"
        "源Y0正性及已经满足的Y0严格递减仍保护。",
        "",
        "已经计算的旧目标梯度保留；用廉价初态Autograd扣除了可分离曲率项。"
        f"Loss {correction['old_loss']:.12g}→{correction['new_loss']:.12g}；"
        f"移除梯度范数{correction['removed_gradient_norm']:.9g}，"
        f"修正后范数{correction['corrected_gradient_norm']:.9g}。"
        "此修正没有新增真实BK forward/backward，也没有使用其他C2的梯度。",
        "",
        "## 实际更新",
        "",
        f"有效主预算更新{len(history)}次；停止原因：{status['stop']}。",
        "",
        "|更新|联合Loss|原训练Loss|sigma0|预测下降|实际下降|拒绝原因|",
        "|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in trials:
        a = row.get("after", {})
        sigma = np.exp(row["sigma_profile"]["chosen_log_sigma0"])
        lines.append(
            f"|{row['update']}/{row['attempt']}|{a.get('total_loss')}|"
            f"{row['initial']['original_loss']:.12g}|{sigma:.12g}|"
            f"{row['predicted_decrease']:.9g}|{row.get('actual_decrease')}|"
            f"{', '.join(row['reasons']) or '无'}|"
        )
    lines += [
        "",
        "|MC|Y|负谱前→后|floor前→后|回升前→后|严格递减违规前→后|平段前→后|",
        "|---:|---:|---|---|---|---|---|",
    ]
    compare = [(100000, baseline, final)]
    if high["executed"]:
        compare.append((500000, high["before"], high["after"]))
    for mc, b, a in compare:
        for i, y in enumerate((0, 2, 4, 6, 8, 10)):
            cols = [
                f"{b[n][i]}→{a[n][i]}"
                for n in (
                    "negative_count",
                    "floor_violations",
                    "rising_intervals",
                    "strict_violations",
                    "flat_intervals",
                )
            ]
            lines.append(f"|{mc}|{y}|" + "|".join(cols) + "|")
    lines += ["", "|MC|排序|Loss前→后|违规点前→后|log-k宽度前→后|", "|---:|---|---|---|---|"]
    for mc, b, a in compare:
        for pair in ("0_2", "2_4", "0_4", "0_6", "0_8", "0_10"):
            u, v = b["ordering"][pair], a["ordering"][pair]
            lines.append(
                f"|{mc}|{pair}|{u['loss']:.8g}→{v['loss']:.8g}|"
                f"{u['violations']}→{v['violations']}|"
                f"{u['violation_width_logk']:.8g}→{v['violation_width_logk']:.8g}|"
            )
    lines += [
        "",
        "## 平滑性与尚未通过项",
        "",
        "复用现有slope_anomaly：log-k空间有效斜率的局部高通，"
        "正谱以外不取log，不拟合指定幂律或零曲率。"
        "仅在独立积分、MC/seed及径向/快度收敛确认的support上启用平滑Loss，"
        "没有证据的高k相消振荡不作为平滑训练目标。",
        "当前新初态尚无完整六快度平滑证书，当前平滑训练support为0。"
        "**平滑性未通过验收，不把零个训练点或诊断值当作平滑成功。**"
        "本批是正性、严格递减和排序恢复阶段；模块保留证书接口供独立确认后启用。",
        "尚存在的负谱、回升及排序违规见表；不宣称六快度已全部满足条件。",
        "",
        "## 调用次数与成本",
        "",
        f"本批原生BK backward共{len(backwards)}次；"
        f"主预算真实forward为基准1次＋候选{sum(r['BK_forward'] for r in trials)}次；"
        f"最终500000复核{int(high['executed'])}次。已接受计算图复用于下一步反向。",
        f"基准forward/backward分别{backwards[0]['forward_seconds']:.3f}s/"
        f"{backwards[0]['backward_seconds']:.3f}s；训练阶段总耗时"
        f"{status['total_seconds']:.3f}s。",
        f"最终高预算通过现有改善/保护判据：{high['passed']}；拒绝原因：{high.get('reasons', [])}。",
        "原phase2已有500000点轨迹复用于before，不重复演化。",
        "最终点未重新计算梯度；checkpoint不把前一点梯度标成最终点梯度。",
        "",
        "原L-BFGS曲率对属于旧目标及旧参数坐标，只封存，不冒充已恢复到新目标。"
        "新目标复用原reduced-QP。原训练Loss仍是原冻结DIS模型结果，"
        "不是新计算的真实HERA chi2。生产物理核、UV cut、积分及历史acceptance_gate未改变。",
        "",
        "```bash",
        "export PYTHONPATH=src:.testdeps:scripts",
        "python scripts/phase2_spectral_restoration.py --phase audit",
        "python scripts/phase2_spectral_restoration.py --phase baseline",
        "python scripts/phase2_spectral_restoration.py --phase train --updates 3",
        "```",
        "",
        "当前归档在用户取消曲率前已经计算旧基准，因此另保存baseline_no_extra_curvature修正；"
        "从最新代码新建实验时，基准直接不含额外曲率项。",
        "",
    ]
    (root / "RUN_REPORT.md").write_text("\n".join(lines))
    b = np.load(root / "baseline/full_spectra.npz")
    af = (
        Path(history[-1]["path"]) / "full_spectra.npz"
        if history
        else root / "baseline/full_spectra.npz"
    )
    a = np.load(af)
    plot(
        root,
        b["spectrum"],
        a["spectrum"],
        b["k"],
        100000,
        before_label="Phase2 / initial",
        after_label="Six-rapidity restoration",
    )
    signed_zoom(root, b["spectrum"], a["spectrum"], b["k"], 100000)
    if high["executed"]:
        s = np.load(root / "source.npz")
        a = np.load(root / "final_500000/full_spectra.npz")
        plot(
            root,
            s["spectrum500000"],
            a["spectrum"],
            s["k"],
            500000,
            before_label="Phase2 / initial",
            after_label="Six-rapidity restoration",
        )
        signed_zoom(root, s["spectrum500000"], a["spectrum"], s["k"], 500000)
    vals = [baseline["total_loss"]] + [r["after"]["total_loss"] for r in history]
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    ax.plot(range(len(vals)), vals, "o-")
    ax.set(xlabel="Accepted update", ylabel="Six-rapidity objective (no extra curvature)")
    ax.grid(alpha=0.2)
    fig.savefig(root / "loss_updates.png", dpi=160)
    plt.close(fig)
    target = Path(__file__).resolve().parents[1] / "results/phase4_from_phase2"
    target.mkdir(parents=True, exist_ok=True)
    for f in root.rglob("*"):
        if f.is_file() and f.suffix in {".json", ".npz", ".png", ".log", ".txt", ".md"}:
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
    run(parser.parse_args().output)
