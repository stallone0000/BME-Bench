from dataclasses import dataclass


@dataclass
class EEGModelConfig:
    # Tokenization
    sample_rate: int = 200
    patch_seconds: float = 1.0
    max_tokens: int = 4096

    mlp_type: str = "swiglu"
    norm_type: str = "layernorm"
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 12
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    attn_dropout: float = 0.0

    rope_theta: float = 10000.0
    rotary_pct: float = 1.0

    # Encoder Architecture
    encoder_arch: str = "hybrid" # full / factorized / hybrid
    full_attn_every: int = 4
    full_attn_use_spatial_bias: bool = False

    # Legendre Bias
    spatial_bias: str = "legendre" # legendre / none
    spatial_bias_degree: int = 8
    spatial_bias_use_unit_sphere: bool = True
    spatial_bias_scale: float = 1.0

    # Coord embedding weight init
    coord_w_init: float = 0.0

    # Legendre Anchor Kernel
    spatial_ak: str = "legendre_anchor" # legendre_anchor / none
    spatial_ak_num_anchors: int = 32
    spatial_ak_degree: int = 8
    spatial_ak_feat_dim: int = 64
    spatial_ak_scale: float = 1.0

    predictor_layers: int = 2
    predictor_n_heads: int = 8
    predictor_mlp_ratio: float = 4.0
    query_token_init_std: float = 0.02
