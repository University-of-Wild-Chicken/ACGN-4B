"""A conditional Alloy rewrite policy with learned splice boundaries and token generation."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Architecture:
    vocabulary: int
    width: int = 1024
    layers: int = 20
    heads: int = 16
    positions: int = 512


class Layer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.heads
        self.width = config.width
        self.norm = nn.LayerNorm(config.width)
        self.qkv = nn.Linear(config.width, 3 * config.width, bias=False)
        self.proj = nn.Linear(config.width, config.width, bias=False)
        self.ffnorm = nn.LayerNorm(config.width)
        self.expand = nn.Linear(config.width, 4 * config.width, bias=False)
        self.contract = nn.Linear(4 * config.width, config.width, bias=False)

    def forward(self, x, previous=None, cache=False):
        batch, length, width = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(
            batch, length, 3, self.heads, width // self.heads
        ).permute(2, 0, 3, 1, 4).unbind(0)
        if previous is not None:
            # During generation a cached prefix is extended by one visible token.
            if length != 1:
                raise ValueError("Incremental decoding expects one token")
            k = torch.cat((previous[0], k), dim=2)
            v = torch.cat((previous[1], v), dim=2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=previous is None)
        x = x + self.proj(y.transpose(1, 2).reshape(batch, length, width))
        x = x + self.contract(F.gelu(self.expand(self.ffnorm(x)), approximate="tanh"))
        return x, (k, v) if cache else None


class RewritePolicy(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.word = nn.Embedding(config.vocabulary, config.width)
        self.position = nn.Embedding(config.positions, config.width)
        # Context, source, kept prefix, deleted span, kept suffix, generated tokens.
        self.segment = nn.Embedding(6, config.width)
        # A bit for each boundary, including insertion with both at the same site.
        self.mark = nn.Embedding(4, config.width)
        self.layers = nn.ModuleList(Layer(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(config.width)
        self.start_query = nn.Linear(config.width, config.width, bias=False)
        self.end_query = nn.Linear(config.width, config.width, bias=False)
        self.end_start = nn.Linear(config.width, config.width, bias=False)
        self.copy_query = nn.Linear(config.width, config.width, bias=False)
        self.copy_gate = nn.Linear(config.width, 1)
        self.apply(self._initialize)
        for layer in self.layers:
            for proj in (layer.proj, layer.contract):
                nn.init.normal_(proj.weight, std=0.02 / (2 * config.layers) ** 0.5)

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Embedding, nn.Linear)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def hidden(self, ids, segments, marks, previous=None, cache=False):
        offset = previous[0][0].size(2) if previous else 0
        positions = torch.arange(offset, offset + ids.size(1), device=ids.device)
        x = self.word(ids) + self.position(positions) + self.segment(segments) + self.mark(marks)
        states = []
        for i, layer in enumerate(self.layers):
            x, state = layer(x, previous[i] if previous else None, cache)
            if cache:
                states.append(state)
        return self.norm(x), states

    def bounds(self, hidden, first, last, starts=None):
        batch = torch.arange(hidden.size(0), device=hidden.device)
        query = hidden[batch, last]
        if starts is None:
            query = self.start_query(query)
            lower = first
        else:
            query = self.end_query(query) + self.end_start(hidden[batch, starts])
            lower = starts
        scores = torch.bmm(hidden, query.unsqueeze(-1)).squeeze(-1).float() / hidden.size(-1) ** 0.5
        positions = torch.arange(hidden.size(1), device=hidden.device)[None, :]
        return scores.masked_fill((positions < lower[:, None]) | (positions > last[:, None]), -torch.inf)

    def token_logprobs(self, decode_hidden, source_hidden, source_ids, source_mask, allowed):
        # Mixture with an attention distribution over literal input tokens. Copying
        # is possible only from the source formula; unchanged context is never emitted for free.
        lexical = F.linear(decode_hidden, self.word.weight).float()
        lexical = lexical.masked_fill(~allowed[:, None, :], -torch.inf).softmax(-1)
        similarity = torch.bmm(self.copy_query(decode_hidden), source_hidden.transpose(1, 2))
        similarity = similarity.float() / self.config.width ** 0.5
        copy = similarity.masked_fill(~source_mask[:, None, :], -torch.inf).softmax(-1)
        weight = torch.sigmoid(self.copy_gate(decode_hidden).float())
        mixture = lexical * (1 - weight)
        mixture = mixture.scatter_add(-1, source_ids[:, None, :].expand_as(copy), copy * weight)
        return mixture.clamp_min(1e-30).log().masked_fill(~allowed[:, None, :], -torch.inf)
