"""Fast checks for the PPO math, conditional heads and configuration."""

from pathlib import Path

import pytest
import torch
from pydantic import ValidationError
from torch import Tensor

from ofrl.agents.actor_critic import TensorObs
from ofrl.agents.distributions import MaskedCategorical
from ofrl.agents.normalize import ObservationNormalizer
from ofrl.agents.policy import Encoder, MLPEncoder, OpenFrontPolicy
from ofrl.agents.ppo import generalized_advantage
from ofrl.train_config import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_masked_categorical_support_and_entropy() -> None:
    logits = torch.tensor([[0.0, 900.0, 0.0], [9.0, 8.0, 7.0]])
    mask = torch.tensor([[True, False, True], [False, False, False]])
    distribution = MaskedCategorical(logits, mask)
    torch.testing.assert_close(distribution.probs, torch.tensor([[0.5, 0, 0.5], [1, 0, 0]]))
    torch.testing.assert_close(
        distribution.entropy(), torch.tensor([torch.log(torch.tensor(2)), 0])
    )
    for _ in range(32):
        sampled = distribution.sample()
        assert sampled[0].item() in (0, 2)
        assert sampled[1].item() == 0
        assert distribution.log_prob(sampled).isfinite().all()


def test_gae_termination_and_truncation() -> None:
    rewards = torch.ones(5, 2)
    values = torch.full((5, 2), 2.0)
    next_values = torch.tensor([[2, 2], [99, 2], [2, 6], [2, 2], [4, 0]], dtype=torch.float32)
    terminated = torch.zeros_like(values, dtype=torch.bool)
    truncated = torch.zeros_like(terminated)
    terminated[1, 0] = True
    truncated[2, 1] = True
    advantages, returns = generalized_advantage(
        rewards, values, next_values, terminated, truncated, gamma=0.5, gae_lambda=0.5
    )
    # The termination discards 99. The truncation uses 6 but stops the trace.
    expected = torch.tensor([[-0.25, 0.125], [-1, 0.5], [0.0625, 2], [0.25, -0.25], [1, -1]])
    torch.testing.assert_close(advantages, expected, rtol=0, atol=0)
    torch.testing.assert_close(returns, expected + 2, rtol=0, atol=0)


def _observation() -> TensorObs:
    return {
        "self": torch.tensor([[1.0, 3], [3, 5]]),
        "neighbors": torch.tensor(
            [[[10.0, 20], [20, 30], [999, 999]], [[30, 40], [40, 50], [50, 60]]]
        ),
        "neighbor_mask": torch.tensor([[1, 1, 0], [1, 1, 1]]),
        "action_mask": torch.ones(2, 17),
        "land_target_mask": torch.tensor([[1, 1, 0], [1, 0, 1]]),
        "sea_target_mask": torch.tensor([[0, 1, 0], [0, 1, 1]]),
    }


def test_joint_log_probability_and_entropy_ignore_inactive_heads() -> None:
    obs = _observation()
    policy = OpenFrontPolicy(MLPEncoder(2, 2, 3, 8), 3)
    # Uniform logits make each applicable contribution calculable by hand.
    with torch.no_grad():
        for parameter in policy.parameters():
            parameter.zero_()
    actions = torch.tensor([[4, 2, 4], [1, 2, 1]])
    evaluation = policy.evaluate(obs, actions)
    expected = torch.tensor([17, 17 * 2 * 5], dtype=torch.float32).log()
    torch.testing.assert_close(evaluation.log_prob, -expected)
    torch.testing.assert_close(torch.stack(list(evaluation.entropies.values())).sum(0), expected)
    actions[0, 1:] = torch.tensor([1, 2])
    torch.testing.assert_close(policy.evaluate(obs, actions).log_prob, evaluation.log_prob)
    sampled, log_prob, _ = policy.act(obs)
    torch.testing.assert_close(policy.evaluate(obs, sampled).log_prob, log_prob)


class _NeighborEncoder(Encoder):
    hidden_size = 2
    has_neighbor_embeddings = True

    def forward(self, obs: TensorObs) -> tuple[Tensor, Tensor]:
        return obs["self"], obs["neighbors"] / 50


def test_pointer_probabilities_permute_with_neighbors_and_masks() -> None:
    policy = OpenFrontPolicy(_NeighborEncoder(), 3)
    obs = _observation()
    kind = torch.tensor([1, 2])
    order = torch.tensor([2, 0, 1])
    permuted = {
        key: value[:, order]
        if key in ("neighbors", "neighbor_mask", "land_target_mask", "sea_target_mask")
        else value
        for key, value in obs.items()
    }
    original = policy.target_distribution(obs, kind).probs
    assert original[0, 2] == original[1, 0] == 0
    torch.testing.assert_close(policy.target_distribution(permuted, kind).probs, original[:, order])


def test_observation_moments_ignore_padding() -> None:
    obs = _observation()
    normalizer = ObservationNormalizer(obs)
    normalizer.update({key: tensor[:1] for key, tensor in obs.items()})
    normalizer.update({key: tensor[1:] for key, tensor in obs.items()})
    moments = normalizer.state_dict()
    assert moments["moments.neighbors.count"].item() == 5
    torch.testing.assert_close(
        moments["moments.neighbors.mean"], torch.tensor([30, 40], dtype=torch.float64)
    )
    torch.testing.assert_close(
        moments["moments.neighbors.variance"], torch.full((2,), 200, dtype=torch.float64)
    )
    normalized = normalizer(obs)
    torch.testing.assert_close(normalized["neighbors"][0, 2], torch.zeros(2))
    torch.testing.assert_close(normalized["land_target_mask"], obs["land_target_mask"])


def test_policy_and_observation_normalizer_checkpoint_round_trip(tmp_path: Path) -> None:
    obs = _observation()
    actions = torch.tensor([[1, 1, 3], [11, 2, 0]])
    normalizer = ObservationNormalizer(obs)
    normalizer.update(obs)
    policy = OpenFrontPolicy(MLPEncoder(2, 2, 3, 8), 3)
    path = tmp_path / "checkpoint.pt"
    torch.save({"policy": policy.state_dict(), "normalizer": normalizer.state_dict()}, path)
    state = torch.load(path, weights_only=True)
    restored = OpenFrontPolicy(MLPEncoder(2, 2, 3, 8), 3)
    restored.load_state_dict(state["policy"])
    restored_normalizer = ObservationNormalizer(obs)
    restored_normalizer.load_state_dict(state["normalizer"])

    torch.testing.assert_close(
        policy.evaluate(normalizer(obs), actions).log_prob.exp(),
        restored.evaluate(restored_normalizer(obs), actions).log_prob.exp(),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("path", sorted(CONFIGS.rglob("*.toml")), ids=lambda path: path.stem)
def test_training_configs_load(path: Path) -> None:
    config = load_config(path)
    assert config.batch_size > 0


def test_nested_config_overrides_are_typed() -> None:
    path = CONFIGS / "baseline_mlp_sorted.toml"
    config = load_config(
        path, ["env.maps=['plains', 'big_plains']", "env.max_neighbors=24", "ppo.clip_value=false"]
    )
    assert config.env != "cartpole"
    assert config.env.maps == ["plains", "big_plains"]
    assert config.env.max_neighbors == 24
    assert not config.ppo.clip_value
    with pytest.raises(ValidationError):
        load_config(path, ["env.max_neighbors=many"])
    with pytest.raises(ValidationError):
        load_config(path, ["ppo.unknown=0"])
