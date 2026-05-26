"""Constraint functions for CDD."""

import torch
from typing import Callable, Optional
from pathlib import Path

UDLM_MODEL_NAME = "kuleshov-group/udlm-qm9"
SASCORE_DEFAULT_CKPT = Path(__file__).parent / "sascore" / "checkpoints"


class GumbelEmbedder:
    """Converts soft token distributions to embeddings via UDLM embedding matrix."""

    def __init__(self, udlm_model_name: str = UDLM_MODEL_NAME, device: Optional[torch.device] = None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        from sascore.utils import extract_embedding_from_udlm
        emb_matrix, info = extract_embedding_from_udlm(udlm_model_name, device=self.device)
        self.vocab_size = info["vocab_size"]
        self.embedding_dim = info["embedding_dim"]
        self.embedding_matrix = emb_matrix

    def soft_to_embedding(self, soft_probs: torch.Tensor) -> torch.Tensor:
        """Convert soft token distribution to embedding sequence."""
        batch_size, seq_len, vocab_size = soft_probs.shape
        flat = soft_probs.view(-1, vocab_size)
        emb_matrix = self.embedding_matrix.to(device=flat.device, dtype=flat.dtype)
        embedded = flat @ emb_matrix
        return embedded.view(batch_size, seq_len, self.embedding_dim)


class SASCOREWrapper:
    """Wraps trained sascore model for SA score prediction."""

    def __init__(self, checkpoint_path: Optional[str] = None, device: Optional[torch.device] = None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        from cdd.sascore.model import GPT2SASurrogate
        self.model = GPT2SASurrogate(
            gpt2_model_name="gpt2",
            udlm_embedding_path=UDLM_MODEL_NAME,
            freeze_backbone=False,
            dropout=0.1,
        ).to(self.device)

        if checkpoint_path and Path(checkpoint_path).exists():
            ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state_dict"])

        self.model.eval()

    def __call__(self, embeddings: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Predict SA score for a batch of molecular embeddings."""
        if attention_mask is None:
            attention_mask = torch.ones(embeddings.shape[:2], device=self.device, dtype=torch.long)
        return self.model(embeddings, attention_mask)


def _get_latest_sascore_ckpt() -> Optional[str]:
    """Find the most recent sascore checkpoint."""
    if not SASCORE_DEFAULT_CKPT.exists():
        return None
    runs = sorted(SASCORE_DEFAULT_CKPT.glob("run_*"), key=lambda p: p.stat().st_mtime, reverse=True)
    for run in runs:
        best = run / "best_model.pt"
        if best.exists():
            return str(best)
    return None


def delta_g_qm9_sa(
    y_soft: torch.Tensor,
    sascore_model: Optional[SASCOREWrapper] = None,
    τ: float = 4.0,
) -> torch.Tensor:
    """SA constraint violation: max(0, sascore(y) - τ)."""
    if sascore_model is None:
        ckpt = _get_latest_sascore_ckpt()
        if ckpt is None:
            raise RuntimeError("No sascore checkpoint found. Train sascore first.")
        sascore_model = SASCOREWrapper(checkpoint_path=ckpt)

    embedder = GumbelEmbedder()
    embeddings = embedder.soft_to_embedding(y_soft).float()
    sa_scores = sascore_model(embeddings)
    return torch.clamp(sa_scores - τ, min=0)


def make_delta_g_fn(
    sascore_ckpt: Optional[str] = None,
    τ: float = 4.0,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Factory to create a delta_g function for ALM projection (SA constraint)."""
    sascore_model = None
    if sascore_ckpt:
        sascore_model = SASCOREWrapper(checkpoint_path=sascore_ckpt)

    def delta_g_fn(y_soft):
        return delta_g_qm9_sa(y_soft, sascore_model=sascore_model, τ=τ)

    return delta_g_fn