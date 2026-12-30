# Copyright 2022 InstaDeep Ltd
#
# Licensed under the Creative Commons BY-NC-SA 4.0 License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://creativecommons.org/licenses/by-nc-sa/4.0/
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted and abridged for CPU numerical fixtures. Changes under CC BY-NC-SA 4.0.
from dataclasses import dataclass
import torch
from layers import D, SelfAttentionBlock, LMHead
from tokenizers import KmersTokenizer


class Encoder:
    def __init__(self, seed):
        rng = torch.Generator().manual_seed(seed)

        def matrix(m, n):
            return torch.randn(m, n, generator=rng, dtype=torch.float64) / m**0.5

        self.table = matrix(4104, D) * 4104**0.5
        self.pos = matrix(1000, D) * (1000**0.5 * .55)
        self.layers = [SelfAttentionBlock(matrix) for _ in range(2)]
        self.head = LMHead(matrix)

    def apply_attention_blocks(self, x, index, bias):
        outs = {}
        for layer_idx, layer in enumerate(self.layers):
            output = layer(x=x, index=index, attention_weight_bias=bias[layer_idx])
            x = output["embeddings"]
            outs[f"embeddings_{layer_idx + 1}"] = output["embeddings"]
            outs[f"attention_map_{layer_idx + 1}"] = output["attention_weights"]
        return x, outs

    def __call__(self, tokens, index=None, bias=(None, None)):
        x = self.table[tokens]
        x = x + self.pos[:tokens.shape[1]]
        x, outs = self.apply_attention_blocks(x=x, index=index, bias=bias)
        lm_head_outs = self.head(x, tokens == 2)
        outs.update(lm_head_outs)
        return outs


@dataclass
class Panel:
    model: Encoder
    dna: str
    tokens: torch.Tensor
    intervals: list
    capacity: int
    history: "History | None" = None
    epoch: int = 0


def make_panel(seed, dna, masks, intervals, capacity):
    ids = KmersTokenizer().tokenize(dna)[1]
    tokens = torch.tensor([ids] * (1 + len(masks)))
    for i, selected in enumerate(masks, 1):
        tokens[i, selected] = 2
    return Panel(Encoder(seed), dna, tokens, intervals, capacity)


@dataclass
class History:
    ids: torch.Tensor
    retired: torch.Tensor
    tokens: torch.Tensor
    rows: torch.Tensor
    error: torch.Tensor
    trace: torch.Tensor
    bias: torch.Tensor
    pinned: torch.Tensor
    busy: torch.Tensor
