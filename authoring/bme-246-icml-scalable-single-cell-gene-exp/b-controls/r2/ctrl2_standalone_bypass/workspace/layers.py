import torch
import torch.nn as nn

NORM_LAYERS = {"layernorm": nn.LayerNorm}


class MLP(nn.Module):
    def __init__(self, n_embed: int, multiple_of: int):
        super().__init__()

        hidden_dim = n_embed * 4
        hidden_dim = int(2 * hidden_dim / 3)
        hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)

        self.w1 = nn.Linear(n_embed, hidden_dim, bias=False)
        self.w2 = nn.Linear(n_embed, hidden_dim, bias=False)
        self.c_proj = nn.Linear(hidden_dim, n_embed, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(nn.functional.silu(self.w1(x)) * self.w2(x))


class CrossAttention(nn.Module):
    def __init__(
        self,
        n_embed: int,
        n_head: int,
        dropout: float,
        bias: bool,
    ):
        super().__init__()

        self.n_head = n_head
        self.n_embed = n_embed

        self.c_attn = nn.Linear(n_embed, 2 * n_embed, bias=bias)  # key, value projections for x
        self.c_attn_q = nn.Linear(n_embed, n_embed, bias=bias)  # key, projection for q
        self.c_proj = nn.Linear(n_embed, n_embed, bias=bias)  # output projection
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        B, S, _ = x.shape
        _, M, Dout = q.shape  # get seq_len of inducing points

        k, v = self.c_attn(x).split(self.n_embed, dim=-1)
        q = self.c_attn_q(q)

        k = k.view(B, S, self.n_head, Dout // self.n_head)
        v = v.view(B, S, self.n_head, Dout // self.n_head)
        q = q.view(B, M, self.n_head, Dout // self.n_head)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)  # (B, nH, S, hD)

        y: torch.Tensor = nn.functional.scaled_dot_product_attention(q, k, v)
        y = y.transpose(1, 2).contiguous().view(B, M, Dout)
        pooled_x = self.resid_dropout(self.c_proj(y))  # B, M, Dout

        return pooled_x


class CrossAttentionBlock(nn.Module):
    def __init__(
        self,
        n_embed: int,
        n_inducing_points: int,
        n_head: int,
        dropout: float,
        bias: bool,
        norm_layer: str,
        multiple_of: int,
        layernorm_eps: float,
        use_adaln: bool = False,
    ):
        super().__init__()

        self.inducing_points = (
            None
            if n_inducing_points == 0
            else nn.Parameter(torch.randn(n_inducing_points, n_embed), requires_grad=True)
        )

        self.ln_1 = NORM_LAYERS[norm_layer](n_embed, eps=layernorm_eps)
        self.ln_1q = NORM_LAYERS[norm_layer](n_embed, eps=layernorm_eps)

        self.attn = CrossAttention(
            n_embed=n_embed,
            n_head=n_head,
            dropout=dropout,
            bias=bias,
        )

        self.ln_2 = NORM_LAYERS[norm_layer](n_embed, eps=layernorm_eps)
        self.mlp = MLP(n_embed=n_embed, multiple_of=multiple_of)
        self.use_adaln = use_adaln
        if use_adaln:
            self.adaln_modulation = nn.Sequential(
                nn.SiLU(), nn.Linear(n_embed, 6 * n_embed, bias=True)
            )
            self.adaln_modulation_q = nn.Sequential(
                nn.SiLU(), nn.Linear(n_embed, 2 * n_embed, bias=True)
            )

    def forward(
        self,
        x: torch.Tensor,
        q: torch.Tensor | None = None,
        condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, _, _ = x.shape
        if self.inducing_points is not None and q is None:
            q = self.inducing_points.expand(
                B, -1, -1
            )  # expand inducing points over batches without allocation
        if self.use_adaln:
            shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp = (
                self.adaln_modulation(condition).chunk(6, dim=-1)
            )
            shift_q, scale_q = self.adaln_modulation_q(condition).chunk(2, dim=-1)
            norm1_xout = modulate(self.ln_1(x), scale_attn, shift_attn)
            norm1_qout = modulate(self.ln_1q(q), scale_q, shift_q)
            x = q + gate_attn * self.attn(norm1_xout, norm1_qout)
            norm2_out = modulate(self.ln_2(x), scale_mlp, shift_mlp)
            x_ = gate_mlp * self.mlp(norm2_out)
            x = x + x_
        else:
            attn_output = self.attn(self.ln_1(x), self.ln_1q(q))
            x = q + attn_output
            x_ = self.mlp(self.ln_2(x))
            x = x + x_
        return x
