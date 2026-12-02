"""Categorical actions with explicit support masks."""

from collections.abc import Sequence

import torch
from torch import Tensor


class MaskedCategorical:
    """A fully masked row falls back to the deterministic action at index zero."""

    def __init__(self, logits: Tensor, mask: Tensor | None = None) -> None:
        if mask is not None:
            mask = mask.bool()
            fallback = ~mask.any(dim=-1, keepdim=True)
            mask = torch.cat((mask[..., :1] | fallback, mask[..., 1:]), dim=-1)
            logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
        self.log_probs = logits.log_softmax(dim=-1)
        self.probs = self.log_probs.exp()

    def sample(self, generators: Sequence[torch.Generator] | None = None) -> Tensor:
        if generators is not None:
            return torch.cat(
                [
                    torch.multinomial(row, 1, generator=generator)
                    for row, generator in zip(self.probs, generators, strict=True)
                ]
            )
        return torch.multinomial(self.probs, 1).squeeze(-1)

    def log_prob(self, action: Tensor) -> Tensor:
        return self.log_probs.gather(-1, action.unsqueeze(-1)).squeeze(-1)

    def entropy(self) -> Tensor:
        log_probs = self.log_probs.masked_fill(self.probs == 0, 0)
        return -(self.probs * log_probs).sum(-1)
