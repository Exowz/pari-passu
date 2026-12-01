"""Actor-critic policies and the encoder contract for OpenFront."""

from collections.abc import Sequence
from functools import cache

import torch
from torch import Tensor, nn

from ofrl.agents.actor_critic import Evaluation, Policy, TensorObs
from ofrl.agents.distributions import MaskedCategorical
from ofrl.agents.encoders import Encoder as Encoder
from ofrl.agents.encoders import MLPEncoder as MLPEncoder
from ofrl.agents.encoders import _initialize, make_encoder
from ofrl.agents.model_config import DEFAULT_MODEL, ModelConfig
from ofrl.env.config import ObservationMode
from ofrl.env.features import (
    LAND_ACTION,
    NUM_ACTIONS,
    SEA_ACTIONS,
    TROOP_FRACTIONS,
    feature_sizes,
)


def _output(inputs: int, outputs: int, model: ModelConfig, gain: float) -> nn.Linear:
    layer = nn.Linear(inputs, outputs)
    _initialize((layer,), model, gain=gain)
    return layer


class SlotTargetHead(nn.Module):
    def __init__(self, hidden_size: int, slots: int, model: ModelConfig = DEFAULT_MODEL) -> None:
        super().__init__()
        self.logits = _output(2 * hidden_size, slots, model, model.policy_gain)

    def forward(self, global_embedding: Tensor, kind_embedding: Tensor) -> Tensor:
        return self.logits(torch.cat((global_embedding, kind_embedding), dim=-1))


class PointerTargetHead(nn.Module):
    def __init__(self, hidden_size: int, model: ModelConfig = DEFAULT_MODEL) -> None:
        super().__init__()
        self.query = nn.Linear(2 * hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.score = _output(hidden_size, 1, model, model.policy_gain)
        _initialize((self.query, self.key), model)

    def forward(
        self, global_embedding: Tensor, kind_embedding: Tensor, neighbors: Tensor
    ) -> Tensor:
        query = self.query(torch.cat((global_embedding, kind_embedding), dim=-1))
        return self.score(torch.tanh(query.unsqueeze(1) + self.key(neighbors))).squeeze(-1)


class OpenFrontPolicy(Policy):
    def __init__(self, encoder: Encoder, slots: int, model: ModelConfig | None = None) -> None:
        super().__init__()
        # Direct construction also supports custom encoders without a model config.
        use_pointer = (
            encoder.has_neighbor_embeddings
            if model is None
            else model.resolved_target_head == "pointer"
        )
        model = DEFAULT_MODEL if model is None else model
        hidden = encoder.hidden_size
        self.encoder = encoder
        self.type_head = _output(hidden, NUM_ACTIONS, model, model.policy_gain)
        self.value_head = _output(hidden, 1, model, model.value_gain)
        self.kind_embedding = nn.Embedding(NUM_ACTIONS, hidden)
        if use_pointer:
            self.target_head = PointerTargetHead(hidden, model)
            self.slot_embedding = None
        else:
            self.target_head = SlotTargetHead(hidden, slots, model)
            self.slot_embedding = nn.Embedding(slots, hidden)
        self.troop_head = _output(3 * hidden, len(TROOP_FRACTIONS), model, model.policy_gain)
        target_type = torch.zeros(NUM_ACTIONS, dtype=torch.bool)
        target_type[[LAND_ACTION, *SEA_ACTIONS]] = True
        self.register_buffer("target_type", target_type, persistent=False)
        self.target_type: Tensor

    @classmethod
    def from_config(
        cls, model: ModelConfig, slots: int, observation: ObservationMode = "fair"
    ) -> "OpenFrontPolicy":
        if model.width == "match":
            width = match_width(
                model, reference_parameter_count(), slots=slots, observation=observation
            )
            model = model.model_copy(update={"width": width})
        self_features, neighbor_features = feature_sizes(observation)
        return cls(make_encoder(model, self_features, neighbor_features, slots), slots, model)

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
        if self.slot_embedding is not None:
            target_embedding = self.slot_embedding(target)
        else:
            assert neighbors is not None
            indices = target[:, None, None].expand(-1, 1, neighbors.shape[-1])
            target_embedding = neighbors.gather(1, indices).squeeze(1)
        inputs = torch.cat((embedding, self.kind_embedding(kind), target_embedding), dim=-1)
        return MaskedCategorical(self.troop_head(inputs))

    def demonstration_heads(
        self, obs: TensorObs, action: Tensor
    ) -> tuple[tuple[MaskedCategorical, ...], tuple[Tensor, ...], Tensor]:
        """Teacher-force the target and troop heads with the recorded action."""
        embedding, neighbors = self.encoder(obs)
        kind, target, _ = action.unbind(-1)
        uses_target = self.target_type[kind]
        uses_troops = (kind == LAND_ACTION) | (kind == 2)
        return (
            (
                self._type(obs, embedding),
                self._target(obs, embedding, neighbors, kind),
                self._troops(embedding, neighbors, kind, target.masked_fill(~uses_target, 0)),
            ),
            (torch.ones_like(uses_target), uses_target, uses_troops),
            self.value_head(embedding).squeeze(-1),
        )

    def _run(
        self,
        obs: TensorObs,
        action: Tensor | None,
        *,
        greedy: bool = False,
        generators: Sequence[torch.Generator] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, dict[str, Tensor]]:
        def choose(distribution: MaskedCategorical, head: int) -> Tensor:
            if action is not None:
                return action[:, head]
            if greedy:
                return distribution.log_probs.argmax(dim=-1)
            return distribution.sample(generators)

        embedding, neighbors = self.encoder(obs)
        types = self._type(obs, embedding)
        kind = choose(types, 0)
        uses_target = self.target_type[kind]
        uses_troops = (kind == LAND_ACTION) | (kind == 2)

        targets = self._target(obs, embedding, neighbors, kind)
        target = choose(targets, 1)
        target = target.masked_fill(~uses_target, 0)
        troops = self._troops(embedding, neighbors, kind, target)
        bucket = choose(troops, 2)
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

    def act(
        self,
        obs: TensorObs,
        *,
        greedy: bool = False,
        generators: Sequence[torch.Generator] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        action, log_prob, value, _ = self._run(obs, None, greedy=greedy, generators=generators)
        return action, log_prob, value

    def evaluate(self, obs: TensorObs, action: Tensor) -> Evaluation:
        _, log_prob, value, entropies = self._run(obs, action)
        return Evaluation(log_prob, value, entropies)

    def value(self, obs: TensorObs) -> Tensor:
        embedding, _ = self.encoder(obs)
        return self.value_head(embedding).squeeze(-1)


class CartPolePolicy(Policy):
    def __init__(
        self, inputs: int, actions: int, hidden: int = 64, *, model: ModelConfig = DEFAULT_MODEL
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(inputs, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh()
        )
        _initialize(self.encoder, model)
        self.actor = _output(hidden, actions, model, model.policy_gain)
        self.critic = _output(hidden, 1, model, model.value_gain)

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


@cache
def reference_parameter_count() -> int:
    """Parameter budget for the default MLP with the 16-neighbour fair view."""
    with torch.device("meta"):
        return parameter_count(OpenFrontPolicy.from_config(ModelConfig(), slots=16))


def match_width(
    encoder: ModelConfig,
    target_params: int,
    *,
    slots: int = 16,
    observation: ObservationMode = "fair",
) -> int:
    """Find the closest whole-policy size, breaking ties toward the smaller width."""
    stride = encoder.heads if encoder.encoder == "attention" else 1

    def count(units: int) -> int:
        config = encoder.model_copy(update={"width": units * stride})
        # Count actual parameters without allocating weights or consuming the training RNG.
        with torch.device("meta"):
            return parameter_count(OpenFrontPolicy.from_config(config, slots, observation))

    # Each architecture's count increases strictly with width.
    low = high = 1
    high_count = count(high)
    if high_count >= target_params:
        return stride
    low_count = high_count
    while high_count < target_params:
        low, low_count = high, high_count
        high *= 2
        high_count = count(high)
    while high - low > 1:
        middle = (low + high) // 2
        middle_count = count(middle)
        if middle_count < target_params:
            low, low_count = middle, middle_count
        else:
            high, high_count = middle, middle_count
    return stride * (low if target_params - low_count <= high_count - target_params else high)
