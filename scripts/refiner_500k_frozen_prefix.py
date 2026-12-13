"""One existing Y4 frozen replay also diagnoses its bit-exact failed Y2 prefix."""

import time

import torch
from diagnose_frozen_masks import run
from physical_amplitude import atomic_json, pt, read
from refiner_archive import Q


class Prefix:
    def baseline(self, plan, r, n, direction, weights, history):
        root = Q / "gradient_acceptance/500000/results"
        stem = root / "large_571_y2_mc500000"
        data = pt(str(stem) + ".trajectory.pt")
        prefix = pt(str(stem) + ".replay.pt")
        assert plan.config == prefix.config and plan.seed == prefix.seed
        assert torch.equal(r.detach().cpu(), data["r"])
        assert (
            plan.radial_order == prefix.radial_order and plan.angular_order == prefix.angular_order
        )
        assert plan.steps[: len(prefix.steps)] == prefix.steps
        self.index = int((data["y"] - 2.0).abs().argmin())
        assert len(data["N"]) == 11
        assert torch.equal(history[:11].detach().cpu(), data["N"])
        self.analytic = float(data["gradient"].to(direction.device) @ direction)
        self.weights = weights.detach().cpu()
        self.samples = {}
        self.record = dict(
            status="running",
            samples=500000,
            maxy=2.0,
            shared_Y4_capture=True,
            accepted_steps=len(prefix.steps),
            baseline_max_abs=0.0,
            analytic=self.analytic,
            eps=[],
        )
        self.start = time.monotonic()

    def sample(self, mode, h, sign, history):
        self.samples.setdefault(h, {}).setdefault(mode, {})[sign] = history[self.index].cpu()

    def finish(self):
        for h, modes in self.samples.items():
            fd = {
                mode: float(((v[1] - v[-1]) * self.weights).sum() / (2 * h))
                for mode, v in modes.items()
            }
            uv, other, remainder = (
                fd["dynamic"] - fd["uv"],
                fd["uv"] - fd["all"],
                fd["all"] - self.analytic,
            )
            self.record["eps"].append(
                dict(
                    eps=h,
                    fd=fd,
                    UV_branch_effect=uv,
                    other_branch_effect=other,
                    frozen_branch_FD_minus_VJP=remainder,
                    decomposition_closure=(fd["dynamic"] - self.analytic)
                    - (uv + other + remainder),
                    dynamic_pass=abs(fd["dynamic"] - self.analytic)
                    <= 2e-6 + 5e-4 * abs(self.analytic),
                    frozen_pass=abs(remainder) <= 2e-6 + 5e-4 * abs(self.analytic),
                )
            )
        self.record.update(status="complete", seconds=time.monotonic() - self.start)
        atomic_json(Q / "gradient_acceptance/frozen500k/y4/prefix_y2.json", self.record)


if __name__ == "__main__":
    import fcntl

    root = Q / "gradient_acceptance/500000/results"
    output = Q / "gradient_acceptance/frozen500k/y4"
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / "execution.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    if (
        (output / "decomposition.json").exists()
        and read(output / "decomposition.json")["status"] == "complete"
        and (output / "prefix_y2.json").exists()
    ):
        raise SystemExit(0)
    assert read(root / "large_571_y4_mc500000.json")["status"] == "failed"
    run(
        str(root / "large_571_y4_mc500000"),
        output,
        [2e-5, 1e-5],
        direction="random_0",
        prefix_observer=Prefix(),
    )
