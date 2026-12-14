"""Cheap checks for the network/optimizer transaction and five-Y guards."""

import copy
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from phase4_network_finetuning import NetworkTransaction, rejection_reasons


def test_rejection_restores_network_and_optimizer_momentum():
    model = torch.nn.Linear(2, 1, dtype=torch.float64)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    x = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    model(x).square().sum().backward()
    optimizer.step()
    snapshot = NetworkTransaction(model, optimizer)
    network = copy.deepcopy(model.state_dict())
    state = copy.deepcopy(optimizer.state_dict())
    optimizer.zero_grad(set_to_none=True)
    model(x).square().sum().backward()
    optimizer.step()
    optimizer.param_groups[0]["lr"] = 0.1
    snapshot.restore()
    for name, value in model.state_dict().items():
        assert torch.equal(value, network[name])
    assert optimizer.param_groups[0]["lr"] == state["param_groups"][0]["lr"]
    for i, row in optimizer.state_dict()["state"].items():
        assert torch.equal(row["momentum_buffer"], state["state"][i]["momentum_buffer"])
    assert all(p.grad is None for p in model.parameters())


def test_all_five_targets_remain_protected():
    before = dict(y=[2.0, 4.0, 6.0, 8.0, 10.0], total=2.0)
    for name in [
        "floor_violations",
        "strict_violations",
        "rising_intervals",
        "flat_intervals",
        "per_positivity",
        "per_monotonicity",
    ]:
        before[name] = [0] * 5
    after = copy.deepcopy(before)
    after["total"] = 1.0
    initial = dict(passed=True, chi2_cap_pass=True)
    assert not rejection_reasons(before, after, initial, 2.0, 2.0, 1.0)
    # Improving the aggregate must not destroy a previously satisfied Y10 condition.
    after["floor_violations"][-1] = 1
    assert "Y10.0_floor_violations_increased" in rejection_reasons(
        before, after, initial, 2.0, 2.0, 1.0
    )
    after["floor_violations"][-1] = 0
    initial["passed"] = False
    assert "original_initial_hard_conditions" in rejection_reasons(
        before, after, initial, 2.0, 2.0, 1.0
    )
