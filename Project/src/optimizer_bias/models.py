from __future__ import annotations

import torch
from torch import nn

from .config import ModelConfig


class TwoLayerClassifier(nn.Module):
    """Depth-two scalar-output network with explicit parameter roles."""

    def __init__(self, input_dim: int, config: ModelConfig) -> None:
        super().__init__()
        self.hidden = nn.Linear(input_dim, config.hidden_dim, bias=True)
        self.output = nn.Linear(config.hidden_dim, 1, bias=True)
        self.activation_name = config.activation
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(
            self.hidden.weight,
            a=5**0.5,
            nonlinearity="linear",
        )
        nn.init.zeros_(self.hidden.bias)
        nn.init.xavier_uniform_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.hidden(x)
        if self.activation_name == "relu":
            hidden = torch.relu(hidden)
        return self.output(hidden).squeeze(-1)

    def primary_parameters(self) -> list[nn.Parameter]:
        """Matrix parameters receiving SGD, Adam, or Muon."""

        return [self.hidden.weight]

    def auxiliary_parameters(self) -> list[nn.Parameter]:
        """Parameters trained identically in every optimizer condition."""

        return [self.hidden.bias, self.output.weight, self.output.bias]

    def end_to_end_weight(self) -> torch.Tensor:
        if self.activation_name != "linear":
            raise RuntimeError("end-to-end weight exists only for the linear model")
        return (self.output.weight @ self.hidden.weight).squeeze(0)
