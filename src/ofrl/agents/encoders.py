"""OpenFront encoders for fixed slots and sets of neighbours.

GLPE uses f(x)_i = v(x_i) + tanh(v_pool(mean_j x_j)), from Xu et al.,
Centralized Permutation Equivariant Policy for Cooperative Multi-Agent
Reinforcement Learning (https://arxiv.org/abs/2508.11706). The mean here
excludes padded neighbours.

Activations: the slot MLP uses tanh after both Linear layers. DeepSets uses
ReLU between the Linear layers of phi and rho. GLPE uses tanh on each pooled
projection, ReLU between GLPE layers, and ReLU inside rho. Attention uses
ReLU in the Transformer feed-forward blocks and softmax over attention keys.
The self and neighbour input projections have no activation.
"""

from abc import ABC, abstractmethod
from collections.abc import Iterable

import torch
from torch import Tensor, nn

from ofrl.agents.actor_critic import TensorObs
from ofrl.agents.model_config import DEFAULT_MODEL, ModelConfig


def _initialize_weights(
    weight: Tensor, bias: Tensor | None, model: ModelConfig, gain: float
) -> None:
    if model.init == "torch":
        return
    if model.init == "orthogonal":
        nn.init.orthogonal_(weight, gain=gain)
    else:
        nn.init.xavier_uniform_(weight, gain=gain)
    if bias is not None:
        nn.init.zeros_(bias)


def _initialize(
    layers: Iterable[nn.Module], model: ModelConfig, *, gain: float | None = None
) -> None:
    for module in layers:
        if isinstance(module, nn.Linear):
            _initialize_weights(
                module.weight, module.bias, model, model.hidden_gain if gain is None else gain
            )
        elif isinstance(module, nn.MultiheadAttention) and (
            model.init == "xavier"
            or (model.init == "orthogonal" and model.hidden_gain != DEFAULT_MODEL.hidden_gain)
        ):
            # Preserve the legacy packed projection with the default settings.
            assert module.in_proj_weight is not None
            _initialize_weights(
                module.in_proj_weight, module.in_proj_bias, model, model.hidden_gain
            )


class Encoder(nn.Module, ABC):
    """Both embeddings use `hidden_size` features. Padding follows neighbor_mask."""

    hidden_size: int
    has_neighbor_embeddings: bool

    @abstractmethod
    def forward(self, obs: TensorObs) -> tuple[Tensor, Tensor | None]:
        """Return global (B, H) and optional neighbour (B, N, H) embeddings."""


class MLPEncoder(Encoder):
    def __init__(
        self,
        self_features: int,
        neighbor_features: int,
        slots: int,
        hidden_size: int = 256,
        *,
        model: ModelConfig = DEFAULT_MODEL,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.network = nn.Sequential(
            nn.Linear(self_features + slots * neighbor_features, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )
        _initialize(self.modules(), model)
        self.has_neighbor_embeddings = model.resolved_target_head == "pointer"
        self.neighbor_projection = (
            nn.Linear(neighbor_features, hidden_size) if self.has_neighbor_embeddings else None
        )
        if self.neighbor_projection is not None:
            _initialize((self.neighbor_projection,), model)

    def forward(self, obs: TensorObs) -> tuple[Tensor, Tensor | None]:
        padding = ~obs["neighbor_mask"].bool().unsqueeze(-1)
        neighbors = obs["neighbors"].masked_fill(padding, 0)
        embedding = self.network(torch.cat((obs["self"], neighbors.flatten(1)), dim=-1))
        if self.neighbor_projection is None:
            return embedding, None
        return embedding, self.neighbor_projection(neighbors).tanh().masked_fill(padding, 0)


def masked_mean(rows: Tensor, mask: Tensor) -> Tensor:
    """Mean over real neighbours, with a zero vector for an empty set."""
    real = rows.masked_fill(~mask.unsqueeze(-1), 0)
    return real.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)


def _neighbor_inputs(obs: TensorObs, self_embedding: Tensor, mask: Tensor) -> Tensor:
    neighbors = obs["neighbors"]
    shared = self_embedding.unsqueeze(1).expand(-1, neighbors.shape[1], -1)
    return torch.cat((neighbors, shared), dim=-1).masked_fill(~mask.unsqueeze(-1), 0)


def _mlp(inputs: int, width: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, width), nn.ReLU(), nn.Linear(width, width))


class DeepSetsEncoder(Encoder):
    has_neighbor_embeddings = True

    def __init__(
        self,
        self_features: int,
        neighbor_features: int,
        width: int,
        *,
        model: ModelConfig = DEFAULT_MODEL,
    ) -> None:
        super().__init__()
        self.hidden_size = width
        self.self_embedding = nn.Linear(self_features, width)
        self.phi = _mlp(neighbor_features + width, width)
        self.rho = _mlp(2 * width, width)
        _initialize(self.modules(), model)

    def forward(self, obs: TensorObs) -> tuple[Tensor, Tensor]:
        mask = obs["neighbor_mask"].bool()
        self_embedding = self.self_embedding(obs["self"])
        neighbors = self.phi(_neighbor_inputs(obs, self_embedding, mask))
        pooled = masked_mean(neighbors, mask)
        global_embedding = self.rho(torch.cat((pooled, self_embedding), dim=-1))
        return global_embedding, neighbors.masked_fill(~mask.unsqueeze(-1), 0)


class GLPELayer(nn.Module):
    def __init__(self, inputs: int, width: int) -> None:
        super().__init__()
        self.local = nn.Linear(inputs, width)
        self.pool = nn.Linear(inputs, width)

    def forward(self, rows: Tensor, mask: Tensor) -> Tensor:
        summary = self.pool(masked_mean(rows, mask)).tanh()
        return (self.local(rows) + summary.unsqueeze(1)).masked_fill(~mask.unsqueeze(-1), 0)


class GLPEEncoder(Encoder):
    has_neighbor_embeddings = True

    def __init__(
        self,
        self_features: int,
        neighbor_features: int,
        width: int,
        layers: int = 2,
        *,
        model: ModelConfig = DEFAULT_MODEL,
    ) -> None:
        super().__init__()
        self.hidden_size = width
        self.self_embedding = nn.Linear(self_features, width)
        self.layers = nn.ModuleList(
            GLPELayer(neighbor_features + width if i == 0 else width, width) for i in range(layers)
        )
        self.rho = _mlp(2 * width, width)
        _initialize(self.modules(), model)

    def forward(self, obs: TensorObs) -> tuple[Tensor, Tensor]:
        mask = obs["neighbor_mask"].bool()
        self_embedding = self.self_embedding(obs["self"])
        neighbors = _neighbor_inputs(obs, self_embedding, mask)
        for i, layer in enumerate(self.layers):
            neighbors = layer(neighbors.relu() if i else neighbors, mask)
        pooled = masked_mean(neighbors, mask)
        return self.rho(torch.cat((pooled, self_embedding), dim=-1)), neighbors


class AttentionEncoder(Encoder):
    has_neighbor_embeddings = True

    def __init__(
        self,
        self_features: int,
        neighbor_features: int,
        width: int,
        layers: int = 2,
        heads: int = 4,
        *,
        model: ModelConfig = DEFAULT_MODEL,
    ) -> None:
        super().__init__()
        self.hidden_size = width
        self.self_embedding = nn.Linear(self_features, width)
        self.neighbor_embedding = nn.Linear(neighbor_features + width, width)
        # PPO must evaluate the same policy when collecting and rescoring actions.
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=width,
                nhead=heads,
                dim_feedforward=4 * width,
                dropout=0,
                batch_first=True,
                norm_first=True,
            )
            for _ in range(layers)
        )
        _initialize(self.modules(), model)

    def forward(self, obs: TensorObs) -> tuple[Tensor, Tensor]:
        mask = obs["neighbor_mask"].bool()
        self_embedding = self.self_embedding(obs["self"])
        neighbors = self.neighbor_embedding(_neighbor_inputs(obs, self_embedding, mask))
        tokens = torch.cat((self_embedding.unsqueeze(1), neighbors), dim=1)
        # The self token is always a valid key, including for an empty neighbour set.
        padded_keys = torch.cat((mask.new_zeros((mask.shape[0], 1)), ~mask), dim=1)
        for layer in self.layers:
            tokens = layer(tokens, src_key_padding_mask=padded_keys)
        return tokens[:, 0], tokens[:, 1:].masked_fill(~mask.unsqueeze(-1), 0)


def make_encoder(
    model_config: ModelConfig, self_features: int, neighbor_features: int, slots: int
) -> Encoder:
    """Build an encoder once the whole-policy width has been resolved."""
    width = model_config.width
    if width == "match":
        raise ValueError("Resolve the policy width before building the encoder")
    match model_config.encoder:
        case "mlp":
            return MLPEncoder(self_features, neighbor_features, slots, width, model=model_config)
        case "deepsets":
            return DeepSetsEncoder(self_features, neighbor_features, width, model=model_config)
        case "glpe":
            return GLPEEncoder(
                self_features,
                neighbor_features,
                width,
                model_config.glpe_layers,
                model=model_config,
            )
        case "attention":
            return AttentionEncoder(
                self_features,
                neighbor_features,
                width,
                model_config.attention_layers,
                model_config.heads,
                model=model_config,
            )
