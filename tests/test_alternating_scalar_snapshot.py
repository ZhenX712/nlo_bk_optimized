"""Policy unit test only: immutable scalar snapshots across C2 trial graphs."""

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from phase4_alternating_scalars import FixedScalarLoss
from phase4_joint_scalars import JointLoss


def test_later_scalar_trials_do_not_invalidate_selected_network_graph(monkeypatch):
    # A toy saved-Tensor operation isolates the version-counter issue. This is
    # not a BK forward, coupling gradient validation, or physical benchmark.
    snapshots = []

    def toy_forward(self, n, *, log_c2=None, replay=None):
        snapshots.append(log_c2)
        return (n * log_c2).sum()

    monkeypatch.setattr(JointLoss, "forward", toy_forward)
    model = SimpleNamespace(log_c2=torch.nn.Parameter(torch.tensor(0.2, dtype=torch.float64)))
    bk = SimpleNamespace(k=torch.logspace(-1, 2, 31, dtype=torch.float64))
    layer = FixedScalarLoss(
        bk,
        dict(active_pairs=[(0, 2), (2, 4), (0, 4)], weights={"0_2": 1.0, "2_4": 1.0, "0_4": 1.0}),
        model,
    )
    network_output = torch.nn.Parameter(torch.ones(7, dtype=torch.float64))
    first = layer(network_output)
    with torch.no_grad():
        model.log_c2.add_(0.003)
    second = layer(network_output)
    assert math.isclose(float(snapshots[0]), 0.2)
    assert snapshots[0].data_ptr() != model.log_c2.data_ptr()
    assert all(not value.requires_grad for value in snapshots)
    first.backward()
    torch.testing.assert_close(
        network_output.grad, torch.full_like(network_output, 0.2), rtol=0, atol=0
    )
    assert model.log_c2.grad is None
    assert float(second.detach()) != float(first.detach())
