"""Classification and pairwise ranking losses.

Scores are support logits s(q, e, a): higher means "supported". A batch holds
P pairs laid out as [P correct answers, P hallucinated answers], so the i-th
correct answer and the (P+i)-th hallucinated answer share a question.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def ranking_loss(correct_scores: torch.Tensor, hallucinated_scores: torch.Tensor) -> torch.Tensor:
    """L_rank = log(1 + exp(s(a-) - s(a+))), averaged over pairs."""
    return F.softplus(hallucinated_scores - correct_scores).mean()


def combined_loss(scores: torch.Tensor, n_pairs: int, lambda_rank: float) -> tuple[torch.Tensor, dict[str, float]]:
    """L = L_BCE + lambda * L_rank. With lambda=0 this is standard fine-tuning."""
    if scores.shape[0] != 2 * n_pairs:
        raise ValueError(f"Expected {2 * n_pairs} scores, got {scores.shape[0]}.")
    labels = torch.cat([scores.new_ones(n_pairs), scores.new_zeros(n_pairs)])
    bce = F.binary_cross_entropy_with_logits(scores, labels)
    rank = ranking_loss(scores[:n_pairs], scores[n_pairs:])
    loss = bce + lambda_rank * rank
    return loss, {"loss": loss.item(), "bce": bce.item(), "rank": rank.item()}
