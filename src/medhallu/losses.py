"""Classification and pairwise ranking losses.

Scores are support logits s(q, e, a): higher means "supported". A batch holds
P pairs laid out as [P correct answers, P hallucinated answers], so the i-th
correct answer and the (P+i)-th hallucinated answer share a question.

The ranking term can compare those matched pairs, or, as a control, each correct
answer with another pair's hallucinated answer from the same batch. Both
versions see the same examples and the same number of comparisons; only the
"same question" link differs.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


PAIRINGS = ("matched", "mismatched")


def ranking_loss(correct_scores: torch.Tensor, hallucinated_scores: torch.Tensor) -> torch.Tensor:
    """L_rank = log(1 + exp(s(a-) - s(a+))), averaged over pairs."""
    return F.softplus(hallucinated_scores - correct_scores).mean()


def combined_loss(
    scores: torch.Tensor, n_pairs: int, lambda_rank: float, pairing: str = "matched"
) -> tuple[torch.Tensor, dict[str, float]]:
    """L = L_BCE + lambda * L_rank. With lambda=0 this is standard fine-tuning."""
    if pairing not in PAIRINGS:
        raise ValueError(f"pairing must be one of {PAIRINGS}")
    if scores.shape[0] != 2 * n_pairs:
        raise ValueError(f"Expected {2 * n_pairs} scores, got {scores.shape[0]}.")
    labels = torch.cat([scores.new_ones(n_pairs), scores.new_zeros(n_pairs)])
    bce = F.binary_cross_entropy_with_logits(scores, labels)
    hallucinated = scores[n_pairs:]
    if pairing == "mismatched":
        if n_pairs < 2:  # a lone pair has no other pair to compare with
            return bce, {"loss": bce.item(), "bce": bce.item(), "rank": 0.0}
        hallucinated = hallucinated.roll(1)
    rank = ranking_loss(scores[:n_pairs], hallucinated)
    loss = bce + lambda_rank * rank
    return loss, {"loss": loss.item(), "bce": bce.item(), "rank": rank.item()}
