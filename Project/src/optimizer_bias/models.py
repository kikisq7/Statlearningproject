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


class _Block(nn.Module):
    """Pre-LayerNorm transformer block with explicit causal attention.

    Attention is written out (no fused SDPA kernel) so double backward works
    for the Hessian estimate on every device. q, k, v, and the output
    projection are separate matrices so Muon orthogonalizes each one.
    """

    def __init__(self, d_model: int, n_head: int, seq_len: int) -> None:
        super().__init__()
        self.n_head = n_head
        self.ln1 = nn.LayerNorm(d_model)
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, 4 * d_model, bias=False)
        self.fc_out = nn.Linear(4 * d_model, d_model, bias=False)
        mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool))
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b, t, d = h.shape
        x = self.ln1(h)
        heads = lambda z: z.view(b, t, self.n_head, d // self.n_head).transpose(1, 2)
        q, k, v = heads(self.q(x)), heads(self.k(x)), heads(self.v(x))
        scores = (q @ k.transpose(-2, -1)) / (d // self.n_head) ** 0.5
        scores = scores.masked_fill(~self.mask[:t, :t], float("-inf"))
        attended = (scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(b, t, d)
        h = h + self.proj(attended)
        return h + self.fc_out(torch.nn.functional.gelu(self.fc(self.ln2(h))))


class GPTClassifier(nn.Module):
    """Small GPT-style causal transformer with a scalar logit at the last token.

    Parameter roles mirror the MLP: every 2D matrix inside the blocks receives
    the optimizer under study; embeddings, LayerNorms, and the readout are
    auxiliary and trained identically in every condition.
    """

    def __init__(self, vocab_size: int, seq_len: int, config: ModelConfig) -> None:
        super().__init__()
        self.activation_name = "gelu"
        self.token_embedding = nn.Embedding(vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(seq_len, config.d_model)
        self.blocks = nn.ModuleList(
            _Block(config.d_model, config.n_head, seq_len) for _ in range(config.n_layer)
        )
        self.ln_f = nn.LayerNorm(config.d_model)
        self.output = nn.Linear(config.d_model, 1, bias=True)
        self.n_layer = config.n_layer
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # GPT-2 initialization; residual output projections scaled by depth.
        for name, parameter in self.named_parameters():
            if parameter.ndim == 2:
                std = 0.02
                if name.endswith("proj.weight") or name.endswith("fc_out.weight"):
                    std = 0.02 / (2 * self.n_layer) ** 0.5
                nn.init.normal_(parameter, mean=0.0, std=std)
        nn.init.zeros_(self.output.bias)

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        return self.token_embedding(tokens) + self.position_embedding(positions)[None]

    def forward_embeddings(self, h: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            h = block(h)
        return self.output(self.ln_f(h[:, -1])).squeeze(-1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.forward_embeddings(self.embed(tokens))

    def primary_parameters(self) -> list[nn.Parameter]:
        return [p for block in self.blocks for p in block.parameters() if p.ndim == 2]

    def auxiliary_parameters(self) -> list[nn.Parameter]:
        primary = {id(p) for p in self.primary_parameters()}
        return [p for p in self.parameters() if id(p) not in primary]


def sequence_vocab_size(n_filler: int, n_spurious: int) -> int:
    """Fillers, A0/A1/B0/B1, S_k+/S_k- per spurious marker, and [CLS]."""

    return n_filler + 4 + 2 * n_spurious + 1


def build_model(config) -> nn.Module:
    """Construct the model named by `config.model.architecture`."""

    if config.model.architecture == "gpt":
        vocab = sequence_vocab_size(config.data.n_filler, config.data.n_spurious)
        return GPTClassifier(vocab, config.data.seq_len, config.model)
    return TwoLayerClassifier(config.data.input_dim, config.model)
