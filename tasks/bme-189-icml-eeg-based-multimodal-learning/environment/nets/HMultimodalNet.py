import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from lib.lorentz.manifold import CustomLorentz
from lib.lorentz.LMLR import LorentzMLR


class EEGEncoder(nn.Module):
    """EEG Encoder - outputs (B, F2, 1, target_seq_len)"""

    def __init__(self,
                 chunk_size: int = 151,
                 num_electrodes: int = 60,
                 F1: int = 8,
                 F2: int = 16,
                 D: int = 2,
                 kernel_1: int = 64,
                 kernel_2: int = 16,
                 dropout: float = 0.25,
                 target_seq_len: int = 64):
        super(EEGEncoder, self).__init__()

        self.F1 = F1
        self.F2 = F2
        self.D = D
        self.target_seq_len = target_seq_len

        self.block1 = nn.Sequential(
            nn.Conv2d(1, self.F1, (1, kernel_1), stride=1, padding=(0, kernel_1 // 2), bias=False),
            nn.BatchNorm2d(self.F1, momentum=0.01, affine=True, eps=1e-3),
            nn.Conv2d(self.F1, self.F1 * self.D, (num_electrodes, 1),
                      stride=1, padding=(0, 0), groups=self.F1, bias=False),
            nn.BatchNorm2d(self.F1 * self.D, momentum=0.01, affine=True, eps=1e-3),
            nn.ELU(),
            nn.AvgPool2d((1, 4), stride=4),
            nn.Dropout(p=dropout)
        )

        self.ec1 = nn.Conv2d(self.F1 * self.D, self.F1 * self.D, (1, kernel_2),
                             stride=1, padding=(0, kernel_2 // 2), bias=False, groups=self.F1 * self.D)
        self.ec2 = nn.Conv2d(self.F1 * self.D, self.F2, 1, padding=(0, 0), groups=1, bias=False, stride=1)
        self.ec2_bn = nn.BatchNorm2d(self.F2, momentum=0.01, affine=True, eps=1e-3)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, target_seq_len))

    def forward(self, x):
        """x: (B, num_electrodes, chunk_size) -> (B, 1, target_seq_len, F2)"""
        x = x.unsqueeze(1)
        x = self.block1(x)
        x = self.ec1(x)
        x = self.ec2(x)
        x = self.ec2_bn(x)
        x = self.adaptive_pool(x)
        x = x.permute(0, 2, 3, 1)
        return x


class HypLinear(nn.Module):

    def __init__(self, manifold, in_features, out_features, bias=True):
        super().__init__()
        self.manifold = manifold
        self.in_features = in_features + 1  # +1 for time dimension
        self.out_features = out_features
        self.linear = nn.Linear(self.in_features, out_features, bias=bias)
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.linear.weight, gain=math.sqrt(2))
        if self.linear.bias is not None:
            nn.init.constant_(self.linear.bias, 0)

    def forward(self, x):
        x_space = self.linear(x)
        x_time = ((x_space ** 2).sum(dim=-1, keepdim=True) + self.manifold.k).sqrt()
        return torch.cat([x_time, x_space], dim=-1)


class HypLayerNorm(nn.Module):

    def __init__(self, manifold, in_features):
        super().__init__()
        self.manifold = manifold
        self.layer = nn.LayerNorm(in_features)

    def forward(self, x):
        x_space = x[..., 1:]
        x_space = self.layer(x_space)
        x_time = ((x_space ** 2).sum(dim=-1, keepdim=True) + self.manifold.k).sqrt()
        return torch.cat([x_time, x_space], dim=-1)


class CurvatureAwareCrossAttention(nn.Module):
    def __init__(self, manifold, in_channels, out_channels, num_heads=4,
                 use_weight=True, curvature_prior_init=0.1, eps=1e-6,
                 use_curvature_prior=True):
        super().__init__()
        self.manifold = manifold
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_heads = num_heads
        self.use_weight = use_weight
        self.eps = eps
        self.use_curvature_prior = use_curvature_prior

        self.Wq = nn.ModuleList([HypLinear(manifold, in_channels, out_channels) for _ in range(num_heads)])
        self.Wk = nn.ModuleList([HypLinear(manifold, in_channels, out_channels) for _ in range(num_heads)])
        if use_weight:
            self.Wv = nn.ModuleList([HypLinear(manifold, in_channels, out_channels) for _ in range(num_heads)])

        self.base_temperature = nn.Parameter(torch.tensor(math.sqrt(out_channels)))

        if use_curvature_prior:
            lambda_target = max(curvature_prior_init, 1e-6)
            lambda_raw_init = math.log(math.exp(lambda_target) - 1 + 1e-8)
            self.curvature_prior_weight = nn.Parameter(torch.tensor(lambda_raw_init))
        else:
            self.curvature_prior_weight = None

    def similarity(self, inner_products):
        return 2 * self.manifold.k + 2 * inner_products

    def cinner(self, x, y):
        """Compute Lorentzian inner product: <p,q>_L = <p_s, q_s> - p_t * q_t"""
        x = x.clone()
        x.narrow(-1, 0, 1).mul_(-1)
        return x @ y.transpose(-1, -2)

    def curvature_scaled_temperature(self, curvatures):
        """Compute τ^(m) = τ_0 / sqrt(|K^(m)|) where |K| = 1/k"""
        k_tensor = torch.stack([c.detach() if isinstance(c, torch.Tensor) else torch.tensor(c)
                                for c in curvatures])
        K_magnitude = 1.0 / (k_tensor + self.eps)
        temperatures = self.base_temperature / torch.sqrt(K_magnitude + self.eps)
        return temperatures

    def curvature_prior_bias(self, curvatures):
        """Compute bias^(j) = λ * log(|K^(j)| + ε) where λ > 0 via softplus"""
        if not self.use_curvature_prior or self.curvature_prior_weight is None:
            return None

        k_tensor = torch.stack([c.detach() if isinstance(c, torch.Tensor) else torch.tensor(c)
                                for c in curvatures])
        K_magnitude = 1.0 / (k_tensor + self.eps)
        log_curvatures = torch.log(K_magnitude + self.eps)
        lambda_positive = F.softplus(self.curvature_prior_weight)
        biases = lambda_positive * log_curvatures
        return biases

    def forward(self, modalities, curvatures, return_attn=False, verify_manifold=False):
        """modalities: (B, num_modalities, D+1), curvatures: list of k values"""
        B, num_mod, D_plus_1 = modalities.shape
        device = modalities.device

        if verify_manifold:
            t_flat = modalities.reshape(-1, D_plus_1)
            is_ok, reason = self.manifold.check_on_manifold(t_flat, atol=1e-5, rtol=1e-5)
            if not is_ok:
                raise ValueError(f"CurvatureAwareCrossAttention input not on manifold: {reason}")

        temperatures = self.curvature_scaled_temperature(curvatures).to(device)
        prior_biases = self.curvature_prior_bias(curvatures)
        if prior_biases is not None:
            prior_biases = prior_biases.to(device)

        K_f = self.manifold.k

        all_head_outputs = []
        all_head_attn = []

        for h in range(self.num_heads):
            Q = self.Wq[h](modalities)
            K = self.Wk[h](modalities)
            if self.use_weight:
                V = self.Wv[h](modalities)
            else:
                V = modalities

            inner_products = self.cinner(Q, K)
            base_scores = self.similarity(inner_products)
            temp_scaled_scores = base_scores / temperatures.view(1, num_mod, 1)

            if prior_biases is not None:
                scores_with_prior = temp_scaled_scores + prior_biases.view(1, 1, num_mod)
            else:
                scores_with_prior = temp_scaled_scores

            diag_mask = torch.eye(num_mod, device=device, dtype=modalities.dtype)
            all_scores_masked = scores_with_prior - diag_mask.unsqueeze(0) * 1e9
            attn_weights = F.softmax(all_scores_masked, dim=-1)

            head_outputs = []
            for query_idx in range(num_mod):
                other_indices = [i for i in range(num_mod) if i != query_idx]
                V_others = V[:, other_indices, :]
                weights_others = attn_weights[:, query_idx:query_idx+1, other_indices]
                weights_others = weights_others / (weights_others.sum(dim=-1, keepdim=True) + 1e-8)
                output = self.manifold.mid_point(V_others, weights_others)
                head_outputs.append(output.squeeze(1))

            head_output = torch.stack(head_outputs, dim=1)
            all_head_outputs.append(head_output)
            attn_weights_clean = attn_weights * (1 - diag_mask.unsqueeze(0))
            all_head_attn.append(attn_weights_clean)

        head_stack = torch.stack(all_head_outputs, dim=1)
        outputs = []
        for mod_idx in range(num_mod):
            mod_output = self.manifold.mid_point(head_stack[:, :, mod_idx, :])
            outputs.append(mod_output)
        output = torch.stack(outputs, dim=1)  # (B, num_mod, D'+1)

        if verify_manifold:
            is_ok, reason = self.manifold.check_on_manifold(
                output.reshape(-1, output.shape[-1]), atol=1e-5, rtol=1e-5
            )
            if not is_ok:
                raise ValueError(f"CurvatureAwareCrossAttention output not on manifold: {reason}")

        if return_attn:
            attn_matrix = torch.stack(all_head_attn, dim=1)  # (B, H, num_mod, num_mod)
            return output, attn_matrix
        return output


class HyperbolicFusionModule(nn.Module):
    """
    Hyperbolic Multimodal Fusion Module with Curvature-Oriented Fusion

    1. Project to unified curvature space
    2. Curvature-aware cross attention
    3. Aggregate via Fréchet mean
    """

    def __init__(self,
                 fusion_manifold,
                 feature_dim,
                 hidden_dim,
                 num_heads=4,
                 num_layers=2,
                 curvature_prior_init=0.1,
                 modality_names=None):
        super().__init__()

        if modality_names is None:
            modality_names = ['eeg', 'audio', 'vision']
        self.modality_names = modality_names
        self.num_modalities = len(modality_names)

        self.fusion_manifold = fusion_manifold
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.cross_attention_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()

        for i in range(num_layers):
            in_dim = feature_dim if i == 0 else hidden_dim
            out_dim = hidden_dim

            self.cross_attention_layers.append(
                CurvatureAwareCrossAttention(
                    fusion_manifold, in_dim, out_dim,
                    num_heads=num_heads,
                    curvature_prior_init=curvature_prior_init,
                    use_curvature_prior=(i == 0)
                )
            )
            self.layer_norms.append(HypLayerNorm(fusion_manifold, out_dim))

        self.output_proj = HypLinear(fusion_manifold, hidden_dim, hidden_dim)

    def project_to_unified_curvature(self, x, source_manifold):
        """Project to unified curvature: log → scale by sqrt(k_target/k_source) → exp"""
        if source_manifold.k == self.fusion_manifold.k:
            return x

        v = source_manifold.logmap0(x)
        scale = torch.sqrt(self.fusion_manifold.k / source_manifold.k)
        v_scaled = v * scale
        return self.fusion_manifold.expmap0(v_scaled)

    def forward(self, eeg_features, audio_features, vision_features,
                eeg_manifold, audio_manifold, vision_manifold,
                return_contributions=False, verify_manifold=False):
        """Curvature-Oriented Multimodal Fusion"""
        curvatures = [eeg_manifold.k, audio_manifold.k, vision_manifold.k]

        eeg_proj = self.project_to_unified_curvature(eeg_features, eeg_manifold)
        audio_proj = self.project_to_unified_curvature(audio_features, audio_manifold)
        vision_proj = self.project_to_unified_curvature(vision_features, vision_manifold)

        if verify_manifold:
            for name, feat in [('eeg_proj', eeg_proj), ('audio_proj', audio_proj), ('vision_proj', vision_proj)]:
                is_ok, reason = self.fusion_manifold.check_on_manifold(feat, atol=1e-5, rtol=1e-5)
                if not is_ok:
                    raise ValueError(f"Fusion {name} not on manifold after curvature projection: {reason}")

        modality_features = torch.stack([eeg_proj, audio_proj, vision_proj], dim=1)
        all_attn_weights = []

        x = modality_features
        for i, (attn_layer, ln) in enumerate(zip(self.cross_attention_layers, self.layer_norms)):
            if return_contributions:
                attn_out, attn_weights = attn_layer(x, curvatures, return_attn=True, verify_manifold=verify_manifold)
                all_attn_weights.append(attn_weights)
            else:
                attn_out = attn_layer(x, curvatures, verify_manifold=verify_manifold)

            attn_out = ln(attn_out)

            if verify_manifold:
                is_ok, reason = self.fusion_manifold.check_on_manifold(
                    attn_out.reshape(-1, attn_out.shape[-1]), atol=1e-5, rtol=1e-5
                )
                if not is_ok:
                    raise ValueError(f"Fusion layer {i} output not on manifold after LayerNorm: {reason}")

            x = attn_out

        fused = self.fusion_manifold.mid_point(x)

        if verify_manifold:
            is_ok, reason = self.fusion_manifold.check_on_manifold(fused, atol=1e-5, rtol=1e-5)
            if not is_ok:
                raise ValueError(f"Fused features not on manifold after mid_point: {reason}")

        fused = self.output_proj(fused)

        if verify_manifold:
            is_ok, reason = self.fusion_manifold.check_on_manifold(fused, atol=1e-5, rtol=1e-5)
            if not is_ok:
                raise ValueError(f"Final fused features not on manifold: {reason}")

        if return_contributions:
            contributions = torch.stack(all_attn_weights, 1)
            return fused, contributions

        return fused


class HMultimodalNet(nn.Module):
    """Fixed calibration bank. Inputs are in EEG, EOG, EMG order."""
    def __init__(self, curvature):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(451)
            self.encoders = nn.ModuleList([
                EEGEncoder(num_electrodes=1, F1=8, F2=6, kernel_1=25,
                           kernel_2=5, target_seq_len=2) for _ in range(3)])
            self.spaces = [CustomLorentz(1/c) for c in curvature]
            self.fusion_manifold = CustomLorentz(1/np.mean(curvature))
            self.fusion_module = HyperbolicFusionModule(
                self.fusion_manifold, 12, 8, num_heads=2, num_layers=2,
                curvature_prior_init=0.38, modality_names=['brain','eye','chin'])
            self.classifier = LorentzMLR(self.fusion_manifold, 9, 5)
        self.double().eval()
        with torch.no_grad():
            for layer in self.fusion_module.cross_attention_layers:
                for bank in (layer.Wq, layer.Wk, layer.Wv):
                    for proj in bank:
                        proj.linear.weight.mul_(0.66)
            for norm in self.fusion_module.layer_norms:
                norm.layer.weight.fill_(0.36)

    def _encode_modality(self, waves, encoder, manifold):
        # All ordered pairs of one lead, each pair is a two-second receptive field.
        i, j = np.indices((3, 3)).reshape(2, -1)
        x = torch.from_numpy(np.concatenate([waves[i], waves[j]], axis=1))
        x = encoder(x[:, None] / x.square().mean().sqrt()).flatten(1)
        x = (x - x.mean(0)) / x.std(0, unbiased=False).clamp_min(1e-8)
        return manifold.expmap0(F.pad(0.26*x, (1, 0)))

    def forward(self, waves):
        codes = np.indices((3, 3, 3)).reshape(3, -1)
        features = []
        for m in range(3):
            bank = self._encode_modality(waves[m], self.encoders[m], self.spaces[m])
            pair = 3 * codes[m, :, None] + codes[m, None, :]
            features.append(bank[pair.ravel()])
        fused, attention = self.fusion_module(
            *features, *self.spaces, return_contributions=True, verify_manifold=True)
        return attention, fused, self.classifier(fused)

    def recover(self, case, bank):
        """Return two replay tracks per record, including the pre-roll."""
        raise NotImplementedError("Implement packet recovery")
