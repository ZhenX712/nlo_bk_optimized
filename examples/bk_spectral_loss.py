"""Add to an existing FP64 network training loop; keep its initial constraints.

The caller supplies its real grids, original BK config and reusable formal Filon
plan. This example does not launch training or build a surrogate initial state.
"""

from nlo_torch.spectral_refiner import DifferentiableBKSpectralLoss


def make_constraint(r, k, bk_config, formal_filon_plan):
    # Once per grid/config, outside the training loop. C2 remains fixed.
    return DifferentiableBKSpectralLoss(r, k, bk_config, plan=formal_filon_plan)


def training_step(network, optimizer, log_r_features, constraint, initial_physics_loss):
    optimizer.zero_grad(set_to_none=True)
    N0 = network(log_r_features).reshape_as(constraint.r)  # FP64, physical [0,1]
    result = constraint(N0)  # ONE real adaptive trajectory to Y=10
    loss = result.total_loss + initial_physics_loss(N0)
    loss.backward()  # ONE combined discrete adjoint for all five target spectra
    optimizer.step()
    return result
