"""Check the set encoders, complete policies and fair-view configuration."""

from pathlib import Path
from typing import Literal

import pytest
import torch
from pydantic import ValidationError
from torch import Tensor

from ofrl.agents.actor_critic import TensorObs
from ofrl.agents.encoders import GLPELayer, make_encoder
from ofrl.agents.model_config import EncoderKind, ModelConfig
from ofrl.agents.policy import (
    OpenFrontPolicy,
    PointerTargetHead,
    SlotTargetHead,
    match_width,
    parameter_count,
    reference_parameter_count,
)
from ofrl.env.config import ObservationMode
from ofrl.env.features import (
    LAND_ACTION,
    NUM_ACTIONS,
    SEA_ACTIONS,
    feature_sizes,
)
from ofrl.train_config import TrainConfig, load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SET_ENCODERS = ("deepsets", "glpe", "attention")
NEIGHBOR_KEYS = ("neighbors", "neighbor_mask", "land_target_mask", "sea_target_mask")


@pytest.mark.parametrize("kind", ("mlp", *SET_ENCODERS))
def test_encoder_linear_layers_use_orthogonal_initialization(kind: EncoderKind) -> None:
    torch.manual_seed(31)
    encoder = make_encoder(ModelConfig(encoder=kind, width=16), *feature_sizes("fair"), 16)
    layers = [
        (name, layer)
        for name, layer in encoder.named_modules()
        if isinstance(layer, torch.nn.Linear)
    ]
    assert layers
    for name, layer in layers:
        weight = layer.weight.detach()
        if weight.shape[0] > weight.shape[1]:
            weight = weight.T
        expected = 2 * torch.eye(weight.shape[0])
        torch.testing.assert_close(weight @ weight.T, expected, atol=1e-5, rtol=0, msg=name)
        if layer.bias is not None:
            torch.testing.assert_close(
                layer.bias, torch.zeros_like(layer.bias), atol=0, rtol=0, msg=name
            )


def _observation(mode: ObservationMode = "fair") -> TensorObs:
    self_features, neighbor_features = feature_sizes(mode)
    rng = torch.Generator().manual_seed(14)
    indices = torch.arange(16).expand(3, -1)
    real = indices < torch.tensor([[11], [7], [3]])
    return {
        "self": torch.randn(3, self_features, generator=rng),
        "neighbors": torch.randn(3, 16, neighbor_features, generator=rng),
        "neighbor_mask": real,
        "action_mask": torch.ones(3, NUM_ACTIONS),
        "land_target_mask": real & (indices % 2 == 0),
        "sea_target_mask": real & (indices % 3 != 0),
    }


def _permute(obs: TensorObs, order: Tensor) -> TensorObs:
    return {key: value[:, order] if key in NEIGHBOR_KEYS else value for key, value in obs.items()}


@pytest.mark.parametrize("kind", SET_ENCODERS)
@pytest.mark.parametrize("mode", ("fair", "human"))
def test_set_encoder_equivariance_invariance_and_padding(
    kind: EncoderKind, mode: ObservationMode
) -> None:
    torch.manual_seed(10)
    obs = _observation(mode)
    encoder = make_encoder(ModelConfig(encoder=kind, width=16), *feature_sizes(mode), 16)

    global_embedding, neighbors = encoder(obs)
    assert global_embedding.shape == (3, 16)
    assert neighbors.shape == (3, 16, 16)
    order = torch.randperm(16)
    permuted_global, permuted_neighbors = encoder(_permute(obs, order))
    torch.testing.assert_close(permuted_global, global_embedding, atol=1e-5, rtol=0)
    torch.testing.assert_close(permuted_neighbors, neighbors[:, order], atol=1e-5, rtol=0)

    padded = {
        **obs,
        "neighbors": torch.cat(
            (obs["neighbors"], torch.full((3, 48, feature_sizes(mode)[1]), 999.0)), 1
        ),
        "neighbor_mask": torch.cat((obs["neighbor_mask"], torch.zeros(3, 48, dtype=torch.bool)), 1),
    }
    padded_global, padded_neighbors = encoder(padded)
    torch.testing.assert_close(padded_global, global_embedding, atol=1e-5, rtol=0)
    torch.testing.assert_close(padded_neighbors[:, :16], neighbors, atol=1e-5, rtol=0)
    assert not padded_neighbors[~padded["neighbor_mask"]].any()

    empty = {**obs, "neighbor_mask": torch.zeros_like(obs["neighbor_mask"])}
    empty_global, empty_neighbors = encoder(empty)
    assert empty_global.isfinite().all()
    assert not empty_neighbors.any()
    no_slots = {
        **empty,
        "neighbors": empty["neighbors"][:, :0],
        "neighbor_mask": empty["neighbor_mask"][:, :0],
    }
    no_slots_global, no_slots_neighbors = encoder(no_slots)
    torch.testing.assert_close(no_slots_global, empty_global, atol=1e-5, rtol=0)
    assert no_slots_neighbors.shape == (3, 0, 16)


@pytest.mark.parametrize("kind", SET_ENCODERS)
@pytest.mark.parametrize("mode", ("fair", "human"))
def test_pointer_probabilities_permute_for_land_and_sea_actions(
    kind: EncoderKind, mode: ObservationMode
) -> None:
    torch.manual_seed(22)
    policy = OpenFrontPolicy.from_config(
        ModelConfig(encoder=kind, width=16), slots=16, observation=mode
    )
    obs = _observation(mode)
    order = torch.randperm(16)
    shuffled = _permute(obs, order)
    for action in (LAND_ACTION, *SEA_ACTIONS):
        action_type = torch.full((3,), action)
        probs = policy.target_distribution(obs, action_type).probs
        mask = obs["land_target_mask" if action == LAND_ACTION else "sea_target_mask"]
        assert torch.equal(probs > 0, mask)
        torch.testing.assert_close(
            policy.target_distribution(shuffled, action_type).probs,
            probs[:, order],
            atol=1e-5,
            rtol=0,
        )


def test_slot_mlp_embedding_changes_with_neighbor_order() -> None:
    torch.manual_seed(10)
    obs = _observation()
    encoder = make_encoder(ModelConfig(width=16), *feature_sizes("fair"), 16)
    original, _ = encoder(obs)
    swapped, _ = encoder(_permute(obs, torch.tensor([1, 0, *range(2, 16)])))
    assert not torch.allclose(original, swapped, atol=1e-5, rtol=0)


def test_glpe_layer_formula() -> None:
    layer = GLPELayer(2, 2)
    with torch.no_grad():
        layer.local.weight.copy_(torch.tensor([[2.0, -1.0], [-1.0, 0.5]]))
        layer.local.bias.copy_(torch.tensor([-1.0, 2.0]))
        layer.pool.weight.copy_(torch.tensor([[0.5, 0.0], [0.0, -0.5]]))
        layer.pool.bias.copy_(torch.tensor([0.0, 0.5]))
    rows = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [100.0, -100.0]]])
    mask = torch.tensor([[True, True, False]])
    # The real rows average to (2, 3), so the pooled term is tanh((1, -1)).
    t = 0.7615941559557649
    expected = torch.tensor([[[-1 + t, 2 - t], [1 + t, 1 - t], [0.0, 0.0]]])
    torch.testing.assert_close(layer(rows, mask), expected, atol=1e-7, rtol=0)


@pytest.mark.parametrize(
    "overrides",
    [
        ["model.target_head=unknown"],
        ["model.encoder=attention", "model.width=15", "model.heads=4"],
        ["model.glpe_layers=0"],
        ["model.attention_layers=0"],
        ["model.heads=0"],
        ["model.width=0"],
    ],
)
def test_incompatible_model_settings_are_rejected(overrides: list[str]) -> None:
    with pytest.raises(ValidationError):
        load_config(CONFIGS / "mlp_sorted.toml", overrides)


def test_legacy_width_and_model_width_load_to_the_same_policy() -> None:
    legacy = load_config(CONFIGS / "smoke.toml", ["hidden_size=48"])
    current = load_config(CONFIGS / "smoke.toml", ["model.width=48"])
    assert legacy.model.width == 48
    assert legacy == current


def _shared_settings(config: TrainConfig) -> dict[str, object]:
    return config.model_dump(exclude={"model": True, "env": {"neighbor_order", "max_neighbors"}})


def test_comparison_configs_share_settings_and_match_parameters() -> None:
    baseline = load_config(CONFIGS / "mlp_sorted.toml")
    assert baseline == load_config(CONFIGS / "baseline_mlp_sorted.toml")
    assert baseline.model == ModelConfig()
    assert baseline.total_steps == 10_000_000
    target = reference_parameter_count()
    with torch.device("meta"):
        assert parameter_count(OpenFrontPolicy.from_config(baseline.model, slots=16)) == target

    for name in ("mlp_sorted", "mlp_shuffled", "mlp_arbitrary", *SET_ENCODERS):
        config = load_config(CONFIGS / f"{name}.toml")
        assert _shared_settings(config) == _shared_settings(baseline)
        assert config.env != "cartpole"
        assert config.env.max_neighbors == 16
        assert config.model.encoder == name.split("_")[0]
        assert config.env.neighbor_order == (
            name.split("_")[1] if name.startswith("mlp") else "shuffled"
        )
        with torch.device("meta"):
            policy = OpenFrontPolicy.from_config(config.model, config.env.max_neighbors)
        count = parameter_count(policy)
        width = policy.encoder.hidden_size
        assert abs(count - target) / target <= 0.05
        assert match_width(config.model, target) == width
        stride = config.model.heads if name == "attention" else 1
        with torch.device("meta"):
            for alternative in (width - stride, width + stride):
                model = config.model.model_copy(update={"width": alternative})
                other_count = parameter_count(OpenFrontPolicy.from_config(model, slots=16))
                assert abs(count - target) <= abs(other_count - target)

        if not name.startswith("mlp"):
            full = load_config(CONFIGS / f"{name}_full.toml")
            assert full == config.model_copy(
                update={"env": config.env.model_copy(update={"max_neighbors": 128})}
            )
            assert full.env != "cartpole"
            with torch.device("meta"):
                full_policy = OpenFrontPolicy.from_config(full.model, full.env.max_neighbors)
            assert full_policy.encoder.hidden_size == width
            assert parameter_count(full_policy) == count


@pytest.mark.parametrize(
    "name",
    (
        "mlp_arbitrary",
        "mlp_sorted",
        "mlp_shuffled",
        *SET_ENCODERS,
        *(f"{kind}_full" for kind in SET_ENCODERS),
    ),
)
def test_human_configs_only_change_observation_and_match_parameters(name: str) -> None:
    fair = CONFIGS / f"{name}.toml"
    human = CONFIGS / "human" / fair.name
    assert human.read_text().replace('observation = "human"\n', "") == fair.read_text()
    config = load_config(human)
    assert config.env != "cartpole"
    assert config.env.observation == "human"
    assert config.model.width == "match"
    target = reference_parameter_count()
    assert target == 144_935
    with torch.device("meta"):
        policy = OpenFrontPolicy.from_config(config.model, config.env.max_neighbors, "human")
    assert abs(parameter_count(policy) - target) / target <= 0.05
    if name.startswith("mlp"):
        assert policy.encoder.hidden_size < 256
    if name.endswith("_full"):
        with torch.device("meta"):
            small = OpenFrontPolicy.from_config(config.model, 16, "human")
        assert parameter_count(policy) == parameter_count(small)


@pytest.mark.parametrize("kind", ("mlp", *SET_ENCODERS))
@pytest.mark.parametrize("head", ("slot", "pointer"))
@pytest.mark.parametrize("mode", ("fair", "human"))
def test_target_head_pairs(
    kind: EncoderKind, head: Literal["slot", "pointer"], mode: ObservationMode
) -> None:
    model = ModelConfig(encoder=kind, target_head=head, width="match")
    with torch.device("meta"):
        matched = OpenFrontPolicy.from_config(model, 16, mode)
    budget = reference_parameter_count()
    assert abs(parameter_count(matched) - budget) / budget <= 0.05

    policy = OpenFrontPolicy.from_config(model.model_copy(update={"width": 16}), 16, mode)
    assert isinstance(policy.target_head, SlotTargetHead if head == "slot" else PointerTargetHead)
    assert (policy.slot_embedding is not None) == (head == "slot")
    obs = _observation(mode)
    obs["action_mask"] = torch.zeros_like(obs["action_mask"])
    obs["action_mask"][:, LAND_ACTION] = 1
    allowed = obs["land_target_mask"]
    actions, log_prob, value = policy.act(obs)
    assert (actions[:, 0] == LAND_ACTION).all()
    assert allowed.gather(1, actions[:, 1:2]).all()
    torch.testing.assert_close(policy.evaluate(obs, actions).log_prob, log_prob)
    assert value.isfinite().all()
    kind_tensor = actions[:, 0]
    probs = policy.target_distribution(obs, kind_tensor).probs
    assert torch.equal(probs > 0, allowed)
    padding = ~obs["neighbor_mask"]
    noisy = {**obs, "neighbors": obs["neighbors"].masked_fill(padding.unsqueeze(-1), 999)}
    torch.testing.assert_close(policy.target_distribution(noisy, kind_tensor).probs, probs)
    if kind == "mlp":
        assert policy.encoder.has_neighbor_embeddings == (head == "pointer")
        _, neighbors = policy.encoder(noisy)
        if head == "pointer":
            assert neighbors is not None
            assert not neighbors[padding].any()
        else:
            assert neighbors is None


@pytest.mark.parametrize("kind", ("mlp", *SET_ENCODERS))
def test_crossed_target_logits_are_not_equivariant(kind: EncoderKind) -> None:
    torch.manual_seed(22)
    head = "pointer" if kind == "mlp" else "slot"
    policy = OpenFrontPolicy.from_config(ModelConfig(encoder=kind, target_head=head, width=16), 16)
    obs = _observation()
    order = torch.randperm(16)
    action = torch.full((3,), LAND_ACTION)

    def logits(inputs: TensorObs) -> Tensor:
        embedding, neighbors = policy.encoder(inputs)
        kind_embedding = policy.kind_embedding(action)
        if isinstance(policy.target_head, PointerTargetHead):
            assert neighbors is not None
            return policy.target_head(embedding, kind_embedding, neighbors)
        return policy.target_head(embedding, kind_embedding)

    original = logits(obs)
    permuted = logits(_permute(obs, order))
    real = obs["neighbor_mask"][:, order]
    assert not torch.allclose(permuted[real], original[:, order][real], atol=1e-5, rtol=0)
