"""Print the complete policy parameter budgets for the comparison configs."""

from pathlib import Path

import torch

from ofrl.agents.policy import OpenFrontPolicy, parameter_count, reference_parameter_count
from ofrl.train_config import load_config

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
)


def main() -> None:
    target = reference_parameter_count()
    print("| Mode | Variant | Encoder | Width | Total parameters | Difference from target |")
    print("| --- | --- | --- | ---: | ---: | ---: |")
    for directory in (CONFIGS, CONFIGS / "human"):
        for name in VARIANTS:
            config = load_config(directory / f"{name}.toml")
            assert config.env != "cartpole"
            with torch.device("meta"):
                policy = OpenFrontPolicy.from_config(
                    config.model, config.env.max_neighbors, config.env.observation
                )
            total = parameter_count(policy)
            difference = (total - target) / target
            print(
                f"| {config.env.observation} | {name} | {config.model.encoder} | "
                f"{policy.encoder.hidden_size} | {total:,} | {difference:+.2%} |"
            )


if __name__ == "__main__":
    main()
