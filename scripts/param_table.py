"""Print the complete policy parameter budgets for the comparison configs."""

from pathlib import Path

import torch

from ofrl.agents.policy import OpenFrontPolicy, parameter_count, reference_parameter_count
from ofrl.train_config import load_config

CONFIG_OVERRIDES = {
    "deepsets_slot": ("deepsets", ["model.target_head=slot"]),
    "attention_slot": ("attention", ["model.target_head=slot"]),
}

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
VARIANTS = (
    "mlp_arbitrary",
    "mlp_sorted",
    "mlp_shuffled",
    "deepsets",
    "glpe",
    "attention",
    "deepsets_full",
    "glpe_full",
    "attention_full",
    "ablations/mlp_pointer",
    "ablations/glpe_slot",
    "deepsets_slot",
    "attention_slot",
)


def main() -> None:
    target = reference_parameter_count()
    print("| Mode | Variant | Encoder | Head | Width | Total parameters | Difference from target |")
    print("| --- | --- | --- | --- | ---: | ---: | ---: |")
    for directory in (CONFIGS, CONFIGS / "human"):
        for name in VARIANTS:
            stem, overrides = CONFIG_OVERRIDES.get(name, (name, []))
            config = load_config(directory / f"{stem}.toml", overrides)
            assert config.env != "cartpole"
            with torch.device("meta"):
                policy = OpenFrontPolicy.from_config(
                    config.model, config.env.max_neighbors, config.env.observation
                )
            total = parameter_count(policy)
            difference = (total - target) / target
            print(
                f"| {config.env.observation} | {name} | {config.model.encoder} | "
                f"{config.model.resolved_target_head} | "
                f"{policy.encoder.hidden_size} | {total:,} | {difference:+.2%} |"
            )


if __name__ == "__main__":
    main()
