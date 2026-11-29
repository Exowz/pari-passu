"""Actor-critic policies and the encoder contract for OpenFront."""

from abc import ABC, abstractmethod
from collections.abc import Iterable

import torch
from torch import Tensor, nn

from ofrl.agents.actor_critic import Evaluation, Policy, TensorObs
from ofrl.agents.distributions import MaskedCategorical
from ofrl.env.features import LAND_ACTION, NUM_ACTIONS, SEA_ACTIONS, TROOP_FRACTIONS


def _initialize(layers: Iterable[nn.Module]) -> None:
    for module in layers:
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=2**0.5)
            if module.bias is not None:
                nn.init.zeros_(module.bias)


def _output(inputs: int, outputs: int, gain: float = 0.01) -> nn.Linear:
    layer = nn.Linear(inputs, outputs)
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


class Encoder(nn.Module, ABC):
    """Both embeddings use `hidden_size` features. Padding follows neighbor_mask."""

    hidden_size: int
    has_neighbor_embeddings: bool

    @abstractmethod
    def forward(self, obs: TensorObs) -> tuple[Tensor, Tensor | None]:
        """Return global (B, H) and optional neighbour (B, N, H) embeddings."""


class MLPEncoder(Encoder):
    has_neighbor_embeddings = False

    def __init__(
        self, self_features: int, neighbor_features: int, slots: int, hidden_size: int = 256
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.network = nn.Sequential(
            nn.Linear(self_features + slots * neighbor_features, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )
        _initialize(self.network)

    def forward(self, obs: TensorObs) -> tuple[Tensor, None]:
        neighbors = obs["neighbors"].masked_fill(~obs["neighbor_mask"].bool().unsqueeze(-1), 0)
        return self.network(torch.cat((obs["self"], neighbors.flatten(1)), dim=-1)), None


class SlotTargetHead(nn.Module):
    def __init__(self, hidden_size: int, slots: int) -> None:
        super().__init__()
        self.logits = _output(2 * hidden_size, slots)

    def forward(self, global_embedding: Tensor, kind_embedding: Tensor) -> Tensor:
        return self.logits(torch.cat((global_embedding, kind_embedding), dim=-1))


class PointerTargetHead(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.query = nn.Linear(2 * hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.score = _output(hidden_size, 1)
        _initialize((self.query, self.key))

    def forward(
        self, global_embedding: Tensor, kind_embedding: Tensor, neighbors: Tensor
    ) -> Tensor:
        query = self.query(torch.cat((global_embedding, kind_embedding), dim=-1))
        return self.score(torch.tanh(query.unsqueeze(1) + self.key(neighbors))).squeeze(-1)


class OpenFrontPolicy(Policy):
    def __init__(self, encoder: Encoder, slots: int) -> None:
        super().__init__()
        hidden = encoder.hidden_size
        self.encoder = encoder
        self.type_head = _output(hidden, NUM_ACTIONS)
        self.value_head = _output(hidden, 1, gain=1)
        self.kind_embedding = nn.Embedding(NUM_ACTIONS, hidden)
        if encoder.has_neighbor_embeddings:
            self.target_head = PointerTargetHead(hidden)
            self.slot_embedding = None
        else:
            self.target_head = SlotTargetHead(hidden, slots)
            self.slot_embedding = nn.Embedding(slots, hidden)
        self.troop_head = _output(3 * hidden, len(TROOP_FRACTIONS))
        target_type = torch.zeros(NUM_ACTIONS, dtype=torch.bool)
        target_type[[LAND_ACTION, *SEA_ACTIONS]] = True
        self.register_buffer("target_type", target_type, persistent=False)
        self.target_type: Tensor

    def _type(self, obs: TensorObs, embedding: Tensor) -> MaskedCategorical:
        return MaskedCategorical(self.type_head(embedding), obs["action_mask"])

    def _target(
        self, obs: TensorObs, embedding: Tensor, neighbors: Tensor | None, kind: Tensor
    ) -> MaskedCategorical:
        kind_embedding = self.kind_embedding(kind)
        if isinstance(self.target_head, PointerTargetHead):
            assert neighbors is not None
            logits = self.target_head(embedding, kind_embedding, neighbors)
        else:
            logits = self.target_head(embedding, kind_embedding)
        land = (kind == LAND_ACTION).unsqueeze(-1)
        allowed = torch.where(land, obs["land_target_mask"], obs["sea_target_mask"])
        mask = allowed.bool() & obs["neighbor_mask"].bool() & self.target_type[kind].unsqueeze(-1)
        return MaskedCategorical(logits, mask)

    def target_distribution(self, obs: TensorObs, kind: Tensor) -> MaskedCategorical:
        """Target probabilities conditioned on the action type."""
        embedding, neighbors = self.encoder(obs)
        return self._target(obs, embedding, neighbors, kind)

    def _troops(
        self, embedding: Tensor, neighbors: Tensor | None, kind: Tensor, target: Tensor
    ) -> MaskedCategorical:
        if neighbors is None:
            assert self.slot_embedding is not None
            target_embedding = self.slot_embedding(target)
        else:
            indices = target[:, None, None].expand(-1, 1, neighbors.shape[-1])
            target_embedding = neighbors.gather(1, indices).squeeze(1)
        inputs = torch.cat((embedding, self.kind_embedding(kind), target_embedding), dim=-1)
        return MaskedCategorical(self.troop_head(inputs))

    def _run(
        self, obs: TensorObs, action: Tensor | None
    ) -> tuple[Tensor, Tensor, Tensor, dict[str, Tensor]]:
        embedding, neighbors = self.encoder(obs)
        types = self._type(obs, embedding)
        kind = types.sample() if action is None else action[:, 0]
        uses_target = self.target_type[kind]
        uses_troops = (kind == LAND_ACTION) | (kind == 2)

        targets = self._target(obs, embedding, neighbors, kind)
        target = targets.sample() if action is None else action[:, 1]
        target = target.masked_fill(~uses_target, 0)
        troops = self._troops(embedding, neighbors, kind, target)
        bucket = troops.sample() if action is None else action[:, 2]
        bucket = bucket.masked_fill(~uses_troops, 0)

        log_prob = (
            types.log_prob(kind)
            + targets.log_prob(target).masked_fill(~uses_target, 0)
            + troops.log_prob(bucket).masked_fill(~uses_troops, 0)
        )
        entropies = (
            {}
            if action is None
            else {
                "type": types.entropy(),
                "target": targets.entropy().masked_fill(~uses_target, 0),
                "troops": troops.entropy().masked_fill(~uses_troops, 0),
            }
        )
        return (
            torch.stack((kind, target, bucket), dim=-1) if action is None else action,
            log_prob,
            self.value_head(embedding).squeeze(-1),
            entropies,
        )

    def act(self, obs: TensorObs) -> tuple[Tensor, Tensor, Tensor]:
        action, log_prob, value, _ = self._run(obs, None)
        return action, log_prob, value

    def evaluate(self, obs: TensorObs, action: Tensor) -> Evaluation:
        _, log_prob, value, entropies = self._run(obs, action)
        return Evaluation(log_prob, value, entropies)

    def value(self, obs: TensorObs) -> Tensor:
        embedding, _ = self.encoder(obs)
        return self.value_head(embedding).squeeze(-1)


class CartPolePolicy(Policy):
    def __init__(self, inputs: int, actions: int, hidden: int = 64) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(inputs, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh()
        )
        _initialize(self.encoder)
        self.actor = _output(hidden, actions)
        self.critic = _output(hidden, 1, gain=1)

    def act(self, obs: TensorObs) -> tuple[Tensor, Tensor, Tensor]:
        features = self.encoder(obs["observation"])
        distribution = MaskedCategorical(self.actor(features))
        action = distribution.sample()
        return action, distribution.log_prob(action), self.critic(features).squeeze(-1)

    def evaluate(self, obs: TensorObs, action: Tensor) -> Evaluation:
        features = self.encoder(obs["observation"])
        distribution = MaskedCategorical(self.actor(features))
        return Evaluation(
            distribution.log_prob(action),
            self.critic(features).squeeze(-1),
            {"type": distribution.entropy()},
        )

    def value(self, obs: TensorObs) -> Tensor:
        return self.critic(self.encoder(obs["observation"])).squeeze(-1)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
