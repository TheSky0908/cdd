"""ALM (Augmented Lagrangian Method) projection for Constrained Discrete Diffusion."""

import torch
import torch.nn.functional as F
from typing import Callable


def project_to_simplex(y: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Euclidean projection onto probability simplex."""
    if dim == -1:
        return project_to_simplex(y, dim=-2).squeeze(-1)

    batch_size, seq_len, vocab_size = y.shape
    y_flat = y.view(-1, vocab_size)

    sorted_y, _ = torch.sort(y_flat, dim=-1, descending=True)
    cumsum_y = torch.cumsum(sorted_y, dim=-1)
    indicators = sorted_y - (cumsum_y - 1) / (torch.arange(1, vocab_size + 1, device=y.device, dtype=torch.float32))
    rho = (indicators > 0).sum(dim=-1) - 1
    rho = rho.clamp(min=0)

    theta = (cumsum_y.gather(-1, rho.unsqueeze(-1)) - 1) / (rho.float() + 1).unsqueeze(-1)
    theta = theta.squeeze(-1)

    proj_y = F.relu(y_flat - theta.unsqueeze(-1))
    proj_y = proj_y / proj_y.sum(dim=-1, keepdim=True)

    return proj_y.view(batch_size, seq_len, vocab_size)


def alm_projection(
    q: torch.Tensor,
    delta_g_fn: Callable[[torch.Tensor], torch.Tensor],
    λ_init: float = 0.0,
    μ_init: float = 1.0,
    ρ: float = 2.0,
    μ_max: float = 1000.0,
    inner_iters: int = 100,
    η: float = 1,
    eps: float = 1e-3,
) -> torch.Tensor:
    """CDD ALM projection.

    Projects distribution q onto constraint manifold where delta_g_fn(y) <= 0.
    delta_g_fn returns the violation (positive = constraint violated).
    """
    batch_size, seq_len, vocab_size = q.shape
    y = q.detach().clone()

    λ = torch.full((batch_size,), λ_init, device=q.device, dtype=torch.float32)
    μ = torch.full((batch_size,), μ_init, device=q.device, dtype=torch.float32)
    optimizer = torch.optim.Adam([y], lr=η)

    while True:
        for _ in range(inner_iters):
            optimizer.zero_grad()
            y = y.requires_grad_(True)
            violation = delta_g_fn(y)

            L = - (q * (y + 1e-8).log()).sum(dim=-1).mean()
            L = L + λ.mean() * violation.mean() + (μ.mean() / 2) * violation.mean() ** 2

            L.backward()
            optimizer.step()

            with torch.no_grad():
                y.copy_(project_to_simplex(y))

        y_final = project_to_simplex(y)
        violation = delta_g_fn(y_final)

        with torch.no_grad():
            λ = F.relu(λ + μ * violation)
            μ = torch.min(μ * ρ, torch.full_like(μ, μ_max))

        if violation.max().item() < eps:
            break
        if μ[0].item() >= μ_max:
            break

    return project_to_simplex(y)


def project_to_constraint(
    q: torch.Tensor,
    constraint_fn: Callable[[torch.Tensor], torch.Tensor],
    λ: float = 0.0,
    μ_init: float = 1.0,
    μ_max: float = 1000,
    inner_iter_max: int = 100,
    η: float = 1,
) -> torch.Tensor:
    """High-level wrapper for ALM projection."""
    return alm_projection(
        q,
        constraint_fn,
        λ_init=λ,
        μ_init=μ_init,
        μ_max=μ_max,
        inner_iters=inner_iter_max,
        η=η,
    )