"""Fixed CPU model. Adapted portions are credited in the accompanying record."""
from typing import Optional, Tuple
import torch.nn.functional as F
import enum
import math
import torch
from torch import Tensor, nn

from typing import List

class _TokenInitialization(enum.Enum):
    UNIFORM = 'uniform'
    NORMAL = 'normal'

    @classmethod
    def from_str(cls, initialization: str) -> '_TokenInitialization':
        try:
            return cls(initialization)
        except ValueError:
            valid_values = [x.value for x in _TokenInitialization]
            raise ValueError(f'initialization must be one of {valid_values}')

    def apply(self, x: Tensor, d: int) -> None:
        d_sqrt_inv = 1 / math.sqrt(d)
        if self == _TokenInitialization.UNIFORM:
            nn.init.uniform_(x, a=-d_sqrt_inv, b=d_sqrt_inv)
        elif self == _TokenInitialization.NORMAL:
            nn.init.normal_(x, std=d_sqrt_inv)


class CategoricalFeatureTokenizer(nn.Module):
    category_offsets: Tensor

    def __init__(
        self,
        cardinalities: List[int],
        d_token: int,
        bias: bool,
        padding_idx: int = None,
        initialization: str = None,
    ) -> None:
        super().__init__()
        assert cardinalities, 'cardinalities must be non-empty'
        assert d_token > 0, 'd_token must be positive'
        if initialization is not None:
            initialization_ = _TokenInitialization.from_str(initialization)
        else:
            initialization_ = None

        category_offsets = torch.tensor([0] + cardinalities[:-1]).cumsum(0)
        self.register_buffer('category_offsets', category_offsets, persistent=False)
        self.padding_idx = padding_idx
        self.embeddings = nn.Embedding(sum(cardinalities), d_token, padding_idx=padding_idx, norm_type=2)  # , max_norm=1)
        self.bias = nn.Parameter(Tensor(len(cardinalities), d_token)) if bias else None

        if initialization is not None:
            for parameter in [self.embeddings.weight, self.bias]:
                if parameter is not None:
                    initialization_.apply(parameter, d_token)
                    self._fill_padding_idx_with_zero()

    def _fill_padding_idx_with_zero(self) -> None:
        if self.padding_idx is not None:
            with torch.no_grad():
                self.embeddings.weight[self.padding_idx].fill_(0)

    @property
    def n_tokens(self) -> int:
        """The number of tokens."""
        return len(self.category_offsets)

    @property
    def d_token(self) -> int:
        """The size of one token."""
        return self.embeddings.embedding_dim

    def forward(self, x: Tensor, value: Tensor = None) -> Tensor:
        x = self.embeddings(x.long() + self.category_offsets[None])

        if value is not None:
            value = value.unsqueeze(0).unsqueeze(2).repeat(1, 1, x.shape[2])
            x = value * x

        if self.bias is not None:
            x = x + self.bias[None]
        return x


class Attention(torch.nn.Module):

    def __init__(self, dropout_rate: float = 0.0):
        super(Attention, self).__init__()
        self.dropout_rate = dropout_rate

    def forward(self, q: Tensor, k: Tensor, attn_mask: Optional[Tensor] = None) -> Tensor:

        B, Nt, E = q.shape
        q = q / math.sqrt(E)

        if attn_mask is not None:
            attn = torch.baddbmm(attn_mask, q, k.transpose(-2, -1))
        else:
            attn = torch.bmm(q, k.transpose(-2, -1))

        attn = F.softmax(attn, dim=-1)

        attn = torch.add(attn, attn_mask.transpose(-2, -1))
        attn = F.relu(attn)

        if self.dropout_rate > 0.0:
            attn = F.dropout(attn, p=self.dropout_rate)

        return attn


class MultiHeadAttention(torch.nn.Module):

    def __init__(
            self,
            input_size: int,
            num_heads: int,
            bias: bool = True,
            activation: str = "relu",
            dropout_rate: float = 0.0
            ):

        super(MultiHeadAttention, self).__init__()
        assert input_size % num_heads == 0, f"`input_size`({input_size}) should be divisible by `num_heads`({num_heads})"

        self.input_size = input_size
        self.num_heads = num_heads
        self.bias = bias
        activation_options = dict(relu=F.relu, gelu=F.gelu, silu=F.silu, none=None)
        self.activation = activation_options[activation]
        self.dropout_rate = dropout_rate

        self.linear_q = torch.nn.Linear(input_size, input_size, bias)
        self.linear_k = torch.nn.Linear(input_size, input_size, bias)
        self.linear_v = torch.nn.Linear(input_size, input_size, bias)
        self.linear_o = torch.nn.Linear(input_size, input_size, bias)
        self.attn = Attention(dropout_rate)

    def forward(self, q: Tensor, k: Tensor, v: Tensor, mask: Tensor = None) -> Tensor:
        q, k, v = self.linear_q(q), self.linear_k(k), self.linear_v(v)

        if self.activation is not None:
            q = self.activation(q)
            k = self.activation(k)

        q = self._reshape_to_batches(q)
        k = self._reshape_to_batches(k)
        v = self._reshape_to_batches(v)

        if mask is not None:
            mask = torch.repeat_interleave(mask, self.num_heads, 0)

        y, attn_scores = self._scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = self._reshape_from_batches(y)

        y = self.linear_o(y)
        if self.activation is not None:
            y = self.activation(y)
        return y, attn_scores

    def _reshape_to_batches(self, x: Tensor) -> Tensor:
        batch_size, seq_len, in_feature = x.size()
        sub_dim = in_feature // self.num_heads
        return x.reshape(batch_size, seq_len, self.num_heads, sub_dim) \
            .permute(0, 2, 1, 3) \
            .reshape(batch_size * self.num_heads, seq_len, sub_dim)

    def _reshape_from_batches(self, x: Tensor) -> Tensor:
        batch_size, seq_len, in_feature = x.size()
        batch_size //= self.num_heads
        out_dim = in_feature * self.num_heads
        return x.reshape(batch_size, self.num_heads, seq_len, in_feature) \
            .permute(0, 2, 1, 3) \
            .reshape(batch_size, seq_len, out_dim)

    def _scaled_dot_product_attention(self, q: Tensor, k: Tensor, v: Tensor, attn_mask: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:

        attn = self.attn(q, k, attn_mask)

        output = torch.bmm(attn, v)

        return output, attn


class Branch(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.cat_idxs = []
        self.embeddings = nn.ModuleList()
        for j in range(16):
            token = CategoricalFeatureTokenizer([2], 4, True, padding_idx=1)
            token.embeddings.weight.data[0] = torch.tensor(
                [1., math.cos(j+m), math.sin(j+m), (-1.)**j])
            token.bias.data[0] = torch.tensor([0., .15*math.sin(j), .12, 0.])
            self.embeddings.append(token)
        self.mix = MultiHeadAttention(4, 1, bias=False, activation="none")
        for layer in (self.mix.linear_q, self.mix.linear_k, self.mix.linear_v,
                      self.mix.linear_o):
            layer.weight.data.copy_(torch.eye(4))
        self.mix.linear_q.weight.data.mul_(.34)

    def feature_embedding(self, x: Tensor):
        j = 0
        embeddings = Tensor().to(x.device)
        for feature_idx in list(range(x.shape[1])):
            if feature_idx in self.cat_idxs:
                single_feature = torch.nan_to_num(x[:, feature_idx], nan=self.cat_dims[j]).to(torch.int64)
                feature_values = None
                j += 1
            else:
                single_feature = torch.isnan(x[:, feature_idx]).to(torch.int64)
                feature_values = torch.nan_to_num(x[:, feature_idx], nan=0)
            single_feature_embedding = self.embeddings[feature_idx](single_feature, feature_values)

            single_feature_embedding = torch.swapaxes(single_feature_embedding, 0, 1)
            embeddings = torch.cat([embeddings, single_feature_embedding], dim=1)
        return embeddings

    def forward(self, x):
        missing = x.isnan()
        mask = x.new_zeros((len(x), 16, 16)).masked_fill(missing[:, None], -torch.inf)
        z = self.feature_embedding(x)
        context, _ = self.mix(z, z, z, mask)
        h = (z + context).masked_fill(missing[..., None], 0.)
        return h.sum(1) / (~missing).sum(1, keepdim=True)


class Interaction(nn.Module):
    """Four fixed bottleneck coordinates and depth-two soft trees."""
    def forward(self, hidden, inputs):
        a, b, c = hidden.reshape(-1, 3, 4).unbind(1)
        u = torch.stack((a[:, 0] + .45*a[:, 1], b[:, 0] - .55*b[:, 2],
                         c[:, 0] + .6*c[:, 3], a[:, 3]+b[:, 1]-c[:, 2]), 1)
        split = torch.sigmoid(1.45*u)
        other = split.roll(-1, dims=1)
        return torch.cat((2*split-1, (2*split-1)*(2*other-1)), 1)


class MultimodalSurvivalLearner(nn.Module):
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            self.ms_models = nn.ModuleList([Branch(m) for m in range(3)])
            self.shared_net = Interaction()
            self.cs_subnets = nn.Linear(8, 1, bias=False)
            self.cs_subnets.weight.data[0] = torch.tensor(
                [.62, .99, .76, .50, .41, -.39, .46, -.36])
        self.double().requires_grad_(False).eval()

    def forward(self, *multiple_inputs):
        hidden_representations = list()
        for inputs, model in zip(multiple_inputs, self.ms_models):
            nan_mask = torch.isnan(inputs)

            not_nan_indices = torch.nonzero(~nan_mask.all(1), as_tuple=False).reshape(-1)
            inputs_clean = inputs[not_nan_indices, :]


            modality_output = model(inputs_clean)  # shape [N_valid, D]

            if len(modality_output.shape) == 1:
                modality_output = modality_output.unsqueeze(0)


            modality_output_with_mask = torch.full(
                    (nan_mask.shape[0], modality_output.shape[1]),
                    0.,
                    device=modality_output.device,
                    dtype=modality_output.dtype
            )

            modality_output_with_mask.index_copy_(0, not_nan_indices, modality_output)

            hidden_representations.append(modality_output_with_mask)


        B = hidden_representations[0].shape[0]
        hidden_representations = torch.cat([hidden.view(B, -1) for hidden in hidden_representations], dim=1)

        out = self.shared_net(hidden_representations, multiple_inputs)
        y = self.cs_subnets(out)
        return y.reshape(-1)

    @torch.no_grad()
    def scores(self, x):
        data = torch.as_tensor(x, dtype=torch.float64)
        return torch.cat([self(*chunk.unbind(1)) for chunk in data.split(512)]).numpy()
