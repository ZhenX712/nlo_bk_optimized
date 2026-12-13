"""Frozen production direct DIS, fixed sigma0 and correlated 407-point HERA chi2."""

import hashlib
import importlib.util
import json
import os
import sys
import time
from dataclasses import asdict, replace
from enum import Enum
from pathlib import Path

import numpy as np
import torch
from physical_amplitude import atomic_json, read

from nlo_torch.bk.differentiable import solve_bk_differentiable
from nlo_torch.dipole.table import DipoleTable, save_bk_table

DIS = Path("/home/a/xie/nlobk_formal/smallest_corrected_bk_dis_data/dis/local")
ERRORS = Path(
    "/home/a/xie/nlobk_formal/3phases/inverse_3phases/cross_check/hera_covariance/errors.npz"
)


class DirectHERA:
    def __init__(self, r, bk, source, output):
        self.r, self.bk, self.source, self.output = r, bk, source, Path(output)

    def __call__(self, n):
        import fcntl

        self.output.mkdir(parents=True, exist_ok=True)
        owner = self.output / "prefetch_owner.json"
        if owner.exists():
            pid = read(owner)["pid"]
            while pid != os.getpid() and not (self.output.parent / "HERA_baseline.json").exists():
                process = Path(f"/proc/{pid}/cmdline")
                if not process.exists() or b"refiner_hera_prefetch.py" not in process.read_bytes():
                    break
                if (self.output.parent / "HERA_prefetch_failure.json").exists():
                    raise RuntimeError("Independent HERA baseline prefetch failed")
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(5)
        with (self.output / "evaluation.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return self._calculate(n)

    def _calculate(self, n):
        source = read(Path(self.source["export"]).parent / "evaluation.json")
        sigma0 = source["sigma0_GeVm2"]
        identity = (
            n.detach().cpu().numpy().tobytes()
            + self.r.cpu().numpy().tobytes()
            + np.asarray([self.bk.C2, sigma0], dtype=np.float64).tobytes()
            + json.dumps(
                dict(
                    method="adaptive",
                    seed=7,
                    maxy=10.0,
                    bk={
                        k: v.name if isinstance(v, Enum) else v
                        for k, v in asdict(replace(self.bk, MCINTPOINTS=500000)).items()
                    },
                ),
                sort_keys=True,
            ).encode()
        )
        key = hashlib.sha256(identity).hexdigest()
        out = self.output / key
        out.mkdir(exist_ok=True)
        target = out / "result.json"
        from physical_amplitude import pt

        if (out / "replay.pt").exists():
            assert pt(out / "replay.pt").method == "adaptive", (
                "HERA cache uses a different RK protocol"
            )
        if target.exists():
            return read(target)["total_chi2"]
        start = time.monotonic()
        table = out / "evolution.dat"
        if not table.exists():
            with torch.no_grad():
                flow = solve_bk_differentiable(
                    self.r, n, replace(self.bk, MCINTPOINTS=500000), 10.0, 7, method="adaptive"
                )
            save_bk_table(table, DipoleTable(flow.r, flow.y, flow.N, x0=0.01))
            torch.save(flow.replay.to("cpu"), out / "replay.pt")
            np.savez_compressed(
                out / "trajectory.npz", r=flow.r.cpu(), y=flow.y.cpu(), N=flow.N.cpu()
            )
        assert pt(out / "replay.pt").method == "adaptive"
        atomic_json(
            out / "BK_protocol.json",
            dict(method="adaptive", seed=7, MC=500000, maxy=10.0, C2=self.bk.C2, input_sha256=key),
        )
        if not (out / "formal_audit.json").exists():
            from adaptive_restoration import audited_gauss
            from physical_amplitude import H
            from restoration_long import audit_grid

            trajectory = np.load(out / "trajectory.npz")
            with np.load(self.source["export"]) as exported:
                momenta = exported["k"]
            a, b = audited_gauss(
                out, trajectory["r"], np.log(trajectory["N"]), momenta, trajectory["y"]
            )
            physics = read(H / "input_provenance.json")["formal_config"]
            atomic_json(
                out / "formal_audit.json",
                {
                    name: audit_grid(trajectory["y"], momenta, value, physics)
                    for name, value in (("Gauss24", a), ("Gauss40", b))
                },
            )
        sys.path.insert(0, str(DIS))
        from dis_worker import core, read_manifest

        manifest, rows, points = read_manifest()
        # Reuse the already independently validated production performance backend.
        perf = DIS / "performance_optimization_20261118"
        protocol = read(perf / "performance_manifest.json")
        assert all(core.sha(perf / f) == sha for f, sha in protocol["source_sha256"].items())
        spec = importlib.util.spec_from_file_location(
            "refiner_dis_performance", perf / "validate_performance.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        preflight = out / "performance_preflight.json"
        if not preflight.exists():
            import faulthandler

            arguments = sys.argv
            sys.argv = [
                str(perf / "validate_performance.py"),
                "--input",
                str(table),
                "--c2",
                str(self.bk.C2),
                "--columns",
                "260",
                "412",
                "--repeats",
                "1",
                "--out",
                str(preflight),
            ]
            try:
                module.main()
            except (RuntimeError, AssertionError) as exc:
                atomic_json(preflight, dict(status="failed", error=str(exc)))
            finally:
                sys.argv = arguments
                faulthandler.cancel_dump_traceback_later()
                module.accurate.bk_qg_scrambled_sobol = module.baseline_function
        if read(preflight).get("status") == "passed":
            module.accurate.bk_qg_scrambled_sobol = module.candidate_function
        calc = core.GPUCalculator("smallest")
        calc.set_dipole(table, self.bk.C2)
        with np.load(ERRORS) as e:
            keep = e["keep_x_max_0p004"]
        selected = [a for a in rows if keep[a["column_index"]]]
        required = sorted({a["theory_index"] for a in selected})
        records = core.load_checkpoint(out / "theory_points.jsonl", points)
        with (out / "theory_points.jsonl").open("a", buffering=1) as f:
            for i in required:
                if i not in records:
                    rec = calc.calculate(points[i])
                    records[i] = rec
                    f.write(json.dumps(rec, allow_nan=False) + chr(10))
                    atomic_json(
                        out / "progress.json",
                        dict(
                            completed=len(records),
                            total=len(required),
                            seconds=time.monotonic() - start,
                        ),
                    )
        # Preserve the original analytic elimination of systematic nuisances.
        # Network weights, C2 and sigma0 are fixed throughout this audit.
        objpath = Path("/home/a/xie/nlobk_formal/3phase_gamma_flexible/src/objective.py")
        spec = importlib.util.spec_from_file_location("refiner_hera_objective", objpath)
        obj = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(obj)
        theory = np.full(len(rows), np.nan)
        for row in selected:
            q = records[row["theory_index"]]
            pred = core.project_observables(
                q["FT"], q["FL"], q["FT_error"], q["FL_error"], row["y"]
            )
            theory[row["column_index"]] = sigma0 * pred["sigma_theory"]
        groups = obj.chi2_groups(torch.from_numpy(theory), obj.covariance_blocks(ERRORS, "cpu"))
        total = float(sum(groups.values()))
        atomic_json(
            target,
            dict(
                total_chi2=total,
                groups={k: float(v) for k, v in groups.items()},
                fixed_sigma0=sigma0,
                C2=self.bk.C2,
                points=407,
                seconds=time.monotonic() - start,
                manifest_signature=manifest["run_signature"],
                input_sha256=key,
                precision=dict(
                    BK="float64",
                    DIS_table=str(calc.table.N.dtype),
                    DIS_backend="frozen cuda_accurate production dispatch",
                    chi2="float64",
                ),
                nuisance_treatment="original analytic correlated-systematic profile",
                unconverged=sum(
                    not records[i][p + "_converged"] for i in required for p in ("FT", "FL")
                ),
            ),
        )
        return total
