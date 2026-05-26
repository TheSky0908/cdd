"""Evaluation script for CDD + molecular SA constraint.

Run with:
    python evaluation/cdd_eval.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "sascore"))

import torch
import torch.nn.functional as F
from importlib import import_module

ccd = import_module('ccd')


def run_cdd_with_molecular_sa(
    q: torch.Tensor,
    τ: float = 4.0,
    sascore_ckpt: str = None,
    verbose: bool = True,
):
    """Run CDD with molecular SA constraint and detailed logging.

    Args:
        q: [batch_size, seq_len, vocab_size] normalized prediction distribution
        τ: SA score threshold
        sascore_ckpt: path to sascore checkpoint
        verbose: whether to print detailed optimization trajectory

    Returns:
        y: [batch_size, seq_len, vocab_size] projected distribution
    """
    from cdd.delta_g import SASCOREWrapper, GumbelEmbedder

    sascore_model = SASCOREWrapper(checkpoint_path=sascore_ckpt) if sascore_ckpt else None

    embedder = GumbelEmbedder()

    def delta_g_fn(y):
        embeddings = embedder.soft_to_embedding(y)
        with torch.no_grad():
            sa_scores = sascore_model(embeddings)
        return sa_scores - τ

    if verbose:
        print("=" * 70)
        print("CDD Evaluation - Molecular SA Constraint")
        print("=" * 70)
        print(f"Input q shape: {q.shape}")
        print(f"τ (SA threshold): {τ}")
        print(f"sascore checkpoint: {sascore_ckpt}")
        print()

    # Run ALM projection with verbose logging
    y = run_alm_projection_verbose(q, delta_g_fn, verbose=verbose)

    return y


def run_alm_projection_verbose(
    q: torch.Tensor,
    delta_g_fn,
    λ_init: float = 0.0,
    μ_init: float = 1.0,
    ρ: float = 2.0,
    μ_max: float = 1000.0,
    inner_iters: int = 100,
    η: float = 1e-3,
    eps: float = 1e-3,
    max_outer_iters: int = 50,
    verbose: bool = True,
):
    """Run ALM projection with detailed logging of optimization trajectory.

    Args:
        q: [batch_size, seq_len, vocab_size] normalized prediction distribution
        delta_g_fn: constraint function y -> Δg
        ... (other ALM parameters)

    Returns:
        y: projected distribution
    """
    batch_size, seq_len, vocab_size = q.shape

    y = q.detach().clone().requires_grad_(True)

    λ = torch.full((batch_size,), λ_init, device=q.device, dtype=torch.float32)
    μ = torch.full((batch_size,), μ_init, device=q.device, dtype=torch.float32)

    optimizer = torch.optim.Adam([y], lr=η)

    if verbose:
        print("-" * 70)
        print(f"{'Outer':<6} | {'Inner':<6} | {'λ':<12} | {'μ':<10} | {'Δg':<12} | {'L_kl':<12}")
        print("-" * 70)

    outer_iter = 0
    while True:
        y_proj = ccd.project_to_simplex(y)
        Δg = delta_g_fn(y_proj)

        if F.relu(Δg).max().item() < eps:
            if verbose:
                print(f"\n[CONVERGED] Δg.max = {F.relu(Δg).max().item():.6f} < eps = {eps}")
            break

        if outer_iter >= max_outer_iters:
            if verbose:
                print(f"\n[STOPPED] Reached max_outer_iters = {max_outer_iters}")
            break

        inner_loss_history = []

        for inner in range(inner_iters):
            optimizer.zero_grad()

            y_proj = ccd.project_to_simplex(y)

            Δg_current = delta_g_fn(y_proj)

            L_kl = - (q * (y_proj + 1e-8).log()).sum(dim=-1).mean()
            L_penalty = λ.mean() * Δg_current.mean() + (μ.mean() / 2) * Δg_current.mean() ** 2
            L = L_kl + L_penalty

            L.backward()
            optimizer.step()

            with torch.no_grad():
                y.copy_(ccd.project_to_simplex(y))

                y_proj = ccd.project_to_simplex(y)
                Δg = delta_g_fn(y_proj)

            inner_loss_history.append(L_kl.item())

            if verbose and inner % 20 == 0:
                print(f"{outer_iter:<6} | {inner:<6} | {λ.mean().item():<12.4f} | {μ.mean().item():<10.4f} | {Δg.mean().item():<12.4f} | {L_kl.item():<12.4f}")

        y_final = ccd.project_to_simplex(y)
        Δg_final = delta_g_fn(y_final)

        if verbose:
            avg_inner_loss = sum(inner_loss_history) / len(inner_loss_history)
            print(f"{outer_iter:<6} | {'end':<6} | {λ.mean().item():<12.4f} | {μ.mean().item():<10.4f} | {Δg_final.mean().item():<12.4f} | {avg_inner_loss:<12.4f}")

        with torch.no_grad():
            λ = λ + μ * F.relu(Δg_final).mean(dim=-1)
            μ = torch.min(μ * ρ, torch.full_like(μ, μ_max))

        if F.relu(Δg_final).max().item() < eps:
            if verbose:
                print(f"\n[CONVERGED] After λ/μ update, Δg.max = {F.relu(Δg_final).max().item():.6f}")
            break

        if μ[0].item() >= μ_max:
            if verbose:
                print(f"\n[STOPPED] μ reached μ_max = {μ_max}")
            break

        outer_iter += 1

    if verbose:
        print("-" * 70)

    with torch.no_grad():
        y_final = ccd.project_to_simplex(y)

    return y_final


def main():
    print("CDD Evaluation - Molecular SA Constraint")
    print("=" * 70)

    # Create fake q (normalized distribution)
    # Simulating a batch of 2, sequence length 5, vocab size 40
    torch.manual_seed(42)

    batch_size = 2
    seq_len = 5
    vocab_size = 40

    q = torch.rand(batch_size, seq_len, vocab_size)
    q = q / q.sum(dim=-1, keepdim=True)

    print(f"Created fake q distribution:")
    print(f"  shape: {q.shape}")
    print(f"  sum per batch/seq: {q.sum(dim=-1)[0]}")
    print()

    # Use a dummy delta_g_fn that simulates SA constraint
    # SA scores typically range from ~1 to ~10
    print("Using dummy delta_g_fn (SA constraint simulation):")
    print("  Δg = SA_score(y) - τ, where SA_score is simulated from y")
    print()

    def dummy_delta_g(y):
        # Simulate SA scores: higher entropy (more uniform) -> higher SA score
        entropy = - (y * (y + 1e-8).log()).sum(dim=-1)  # [batch_size, seq_len]
        # Scale entropy to SA range roughly [1, 10]
        sa_scores = 1 + entropy / (torch.log(torch.tensor(vocab_size, dtype=torch.float32, device=y.device)) + 1e-8) * 9
        # Return mean SA across sequence -> [batch_size]
        return sa_scores.mean(dim=-1) - 4.0  # τ = 4.0

    print("Running CDD with dummy SA constraint (τ=4.0)...")
    print()

    y = run_alm_projection_verbose(
        q,
        dummy_delta_g,
        λ_init=0.0,
        μ_init=1.0,
        ρ=2.0,
        μ_max=1000.0,
        inner_iters=50,
        η=1e-3,
        eps=1e-3,
        max_outer_iters=20,
        verbose=True,
    )

    print()
    print("=" * 70)
    print("Results:")
    print(f"  Input q shape: {q.shape}")
    print(f"  Output y shape: {y.shape}")
    print(f"  y sum per batch/seq: {y.sum(dim=-1)[0]}")
    print(f"  y min: {y.min().item():.6f}")
    print(f"  y max: {y.max().item():.6f}")
    print()

    # Show how q and y differ
    print("Comparison of q (input) vs y (output):")
    print(f"  q entropy: {- (q * (q + 1e-8).log()).sum(dim=-1).mean().item():.4f}")
    print(f"  y entropy: {- (y * (y + 1e-8).log()).sum(dim=-1).mean().item():.4f}")
    print(f"  Δg(q): {dummy_delta_g(q).mean().item():.4f}")
    print(f"  Δg(y): {dummy_delta_g(y).mean().item():.4f}")
    print()

    print("Done!")


if __name__ == "__main__":
    main()