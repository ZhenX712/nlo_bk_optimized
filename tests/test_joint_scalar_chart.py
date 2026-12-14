"""Scalar saturation, legacy export, and joint rollback without a BK solve."""

import copy
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from phase4_joint_scalars import PhysicalLogModel
from phase4_network_finetuning import NetworkTransaction


class Original(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.amplitude_network = torch.nn.Linear(1, 1, dtype=torch.float64)
        self.register_buffer(
            "c2_range", torch.tensor([0.30063718202854567, 49.98421257536675], dtype=torch.float64)
        )
        self.register_buffer("sigma0_range", torch.tensor([80.0, 120.0], dtype=torch.float64))
        self.raw_c2 = torch.nn.Parameter(torch.tensor(-4.868951116983708, dtype=torch.float64))
        self.raw_sigma0 = torch.nn.Parameter(torch.tensor(-18.42068072226627, dtype=torch.float64))

    def c2(self):
        return self.c2_range[0] + self.c2_range.diff()[0] * self.raw_c2.sigmoid()

    def sigma0(self):
        return self.sigma0_range[0] + self.sigma0_range.diff()[0] * self.raw_sigma0.sigmoid()


def test_physical_logs_preserve_initial_values_and_restore_legacy():
    original = Original()
    before = (original.c2().detach(), original.sigma0().detach())
    joint = PhysicalLogModel(original)
    assert joint.amplitude_network is original.amplitude_network
    torch.testing.assert_close(joint.c2(), before[0], rtol=0, atol=0)
    torch.testing.assert_close(joint.sigma0(), before[1], rtol=0, atol=0)
    scalar_grad = torch.autograd.grad(joint.sigma0().log(), joint.log_sigma0)[0]
    torch.testing.assert_close(scalar_grad, torch.ones_like(scalar_grad), rtol=0, atol=1e-15)
    with torch.no_grad():
        joint.log_c2.add_(0.01)
        joint.log_sigma0.copy_(joint.log_bounds[1, 0])
    assert bool((joint.scalar_constraints() <= 0).all())
    assert joint.sigma0() > 80
    state = joint.legacy_state()
    assert all(torch.isfinite(v).all() for v in state.values())
    restored = Original()
    restored.load_state_dict(state, strict=True)
    torch.testing.assert_close(restored.c2(), joint.c2(), rtol=1e-15, atol=0)
    torch.testing.assert_close(restored.sigma0(), joint.sigma0(), rtol=1e-15, atol=0)


def test_rejected_trial_restores_both_scalars_network_and_momentum():
    model = PhysicalLogModel(Original())
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    sum(p.square().sum() for p in model.parameters()).backward()
    optimizer.step()
    snapshot = NetworkTransaction(model, optimizer)
    before = copy.deepcopy(model.state_dict())
    state = copy.deepcopy(optimizer.state_dict())
    optimizer.zero_grad()
    sum(p.square().sum() for p in model.parameters()).backward()
    optimizer.step()
    snapshot.restore()
    for name, v in before.items():
        torch.testing.assert_close(model.state_dict()[name], v, rtol=0, atol=0)
    for i, v in state["state"].items():
        torch.testing.assert_close(
            optimizer.state_dict()["state"][i]["momentum_buffer"],
            v["momentum_buffer"],
            rtol=0,
            atol=0,
        )
