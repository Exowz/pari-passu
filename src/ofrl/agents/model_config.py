"""Architecture settings for OpenFront policies."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

type EncoderKind = Literal["mlp", "deepsets", "glpe", "attention"]
type ModelWidth = Annotated[int, Field(strict=True, gt=0)] | Literal["match"]


class ModelConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    encoder: EncoderKind = "mlp"
    width: ModelWidth = 256
    init: Literal["orthogonal", "xavier", "torch"] = "orthogonal"
    hidden_gain: float = Field(default=2**0.5, gt=0)
    policy_gain: float = Field(default=0.01, gt=0)
    value_gain: float = Field(default=1.0, gt=0)
    glpe_layers: int = Field(default=2, gt=0)
    attention_layers: int = Field(default=2, gt=0)
    heads: int = Field(default=4, gt=0)
    target_head: Literal["slot", "pointer"] | None = None

    @model_validator(mode="after")
    def validate_architecture(self) -> Self:
        expected = "slot" if self.encoder == "mlp" else "pointer"
        if self.target_head is not None and self.target_head != expected:
            raise ValueError(f"{self.encoder} requires a {expected} target head")
        if self.encoder == "attention" and self.width != "match" and self.width % self.heads:
            raise ValueError("attention width must be divisible by heads")
        return self


DEFAULT_MODEL = ModelConfig()
INIT_FIELDS = ("init", "hidden_gain", "policy_gain", "value_gain")
