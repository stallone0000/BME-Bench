"""Six-stream pathway model for fixed-feature inference."""
from typing import Dict
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import LayerNorm
from relations import HeteroConv, Relation, scatter

LEAVES = ('clinical_step1', 'clinical', 'blood', 'pathological', 'lymph', 'tumor')


class Pathway(nn.Module):
    def __init__(self):
        super().__init__()
        input_dims = dict.fromkeys((*LEAVES, 'images'), 4)
        hidden_dim = self.hidden_dim = 8
        hidden_dims, hidden_reduction_factors = [], None
        num_bins, dropout = 10, 0.
        self.leaf_encoders = nn.ModuleDict()

        # Structured modalities
        if input_dims.get('clinical_step1', 0) > 0:
            self.leaf_encoders['clinical_step1'] = nn.Linear(input_dims['clinical_step1'], hidden_dim)
        if input_dims.get('clinical', 0) > 0:
            self.leaf_encoders['clinical'] = nn.Linear(input_dims['clinical'], hidden_dim)
        if input_dims.get('blood', 0) > 0:
            self.leaf_encoders['blood'] = nn.Linear(input_dims['blood'], hidden_dim)
        if input_dims.get('pathological', 0) > 0:
            self.leaf_encoders['pathological'] = nn.Linear(input_dims['pathological'], hidden_dim)

        # Image modalities
        if input_dims.get('images', 0) > 0:
            self.leaf_encoders['lymph'] = nn.Linear(input_dims['images'], hidden_dim)
            self.leaf_encoders['tumor'] = nn.Linear(input_dims['images'], hidden_dim)

        # ============================================
        # Layer 1: FULLY HETEROGENEOUS - separate conv per edge type
        # Each leaf node type has its own learned transformation
        # ============================================
        conv1_dict = {}

        # Structured modalities - each gets its own conv
        if 'clinical_step1' in self.leaf_encoders:
            conv1_dict[('clinical_step1', 'to_step', 'step1')] = self._make_conv(hidden_dim, hidden_dim)

        if 'clinical' in self.leaf_encoders:
            conv1_dict[('clinical', 'to_step', 'step2')] = self._make_conv(hidden_dim, hidden_dim)

        if 'blood' in self.leaf_encoders:
            conv1_dict[('blood', 'to_step', 'step2')] = self._make_conv(hidden_dim, hidden_dim)

        if 'pathological' in self.leaf_encoders:
            conv1_dict[('pathological', 'to_step', 'step3')] = self._make_conv(hidden_dim, hidden_dim)

        # Image modalities - each gets its own conv
        if 'lymph' in self.leaf_encoders:
            conv1_dict[('lymph', 'to_step', 'step3')] = self._make_conv(hidden_dim, hidden_dim)
        if 'tumor' in self.leaf_encoders:
            conv1_dict[('tumor', 'to_step', 'step3')] = self._make_conv(hidden_dim, hidden_dim)

        self.conv1 = HeteroConv(conv1_dict, aggr='mean')

        # ============================================
        # Layer 2: FULLY HETEROGENEOUS - Temporal + Skip + Self-loops
        # Each edge type has its own conv
        # ============================================
        self.conv2 = HeteroConv({
            # Temporal edges - distinct convolutions
            ('step1', 'temporal', 'step2'): self._make_conv(hidden_dim, hidden_dim),
            ('step2', 'temporal', 'step3'): self._make_conv(hidden_dim, hidden_dim),
            # Skip connection
            ('step1', 'skip', 'step3'): self._make_conv(hidden_dim, hidden_dim),
            # Self-loops - distinct convolutions per step
            ('step1', 'self', 'step1'): self._make_conv(hidden_dim, hidden_dim),
            ('step2', 'self', 'step2'): self._make_conv(hidden_dim, hidden_dim),
            ('step3', 'self', 'step3'): self._make_conv(hidden_dim, hidden_dim),
        }, aggr='mean')

        self.layer_norms_conv2 = nn.ModuleDict({
            'step1': LayerNorm(hidden_dim),
            'step2': LayerNorm(hidden_dim),
            'step3': LayerNorm(hidden_dim),
        })

        # ============================================
        # Layer 3: Steps -> Master
        # ============================================
        self.conv3 = HeteroConv({
            ('step1', 'to_master', 'master'): self._make_conv(hidden_dim, hidden_dim),
            ('step2', 'to_master', 'master'): self._make_conv(hidden_dim, hidden_dim),
            ('step3', 'to_master', 'master'): self._make_conv(hidden_dim, hidden_dim),
            ('master', 'self', 'master'): self._make_conv(hidden_dim, hidden_dim),
        }, aggr='mean')

        # Activation and Dropout
        self.activation = nn.ReLU()
        self.dropout_layer = nn.Dropout(dropout)

        # ============================================
        # Hazard head
        # ============================================
        if hidden_dims is not None and hidden_reduction_factors is not None:
            final_hidden_dims = [hidden_dim // f for f in hidden_reduction_factors]
        elif hidden_reduction_factors is not None:
            final_hidden_dims = [hidden_dim // f for f in hidden_reduction_factors]
        elif hidden_dims is not None:
            final_hidden_dims = hidden_dims
        else:
            final_hidden_dims = [hidden_dim // 2, hidden_dim // 4]

        layers = []
        prev_dim = hidden_dim
        for hid_dim in final_hidden_dims:
            layers.extend([nn.Linear(prev_dim, hid_dim), nn.ReLU(), nn.Dropout(dropout)])
            prev_dim = hid_dim
        layers.append(nn.Linear(prev_dim, num_bins))
        self.hazard_head = nn.Sequential(*layers)

        self._freeze()
        self.eval()

    @staticmethod
    def _make_conv(a, b):
        return Relation(a, b, bias=False)

    @torch.no_grad()
    def _freeze(self):
        # Fixed phantom checkpoint. Signed channels encode opposite deviations.
        eye = torch.eye(4)
        for i, enc in enumerate(self.leaf_encoders.values()):
            enc.weight.copy_(torch.cat([eye, -eye]))
            enc.bias.zero_()
        for block, strength in zip((self.conv1, self.conv2, self.conv3), (1., .65, 1.)):
            for i, layer in enumerate(block.convs):
                gains = 1 + .22 * torch.cos(torch.arange(4) + i * 2)
                layer.weight.copy_(strength * (torch.diag(gains.repeat(2))
                                   + .12 * torch.eye(8).roll(i % 3 + 1, 0)))
        t = torch.linspace(0, 1, 10)[:, None]
        w = (1-t)*torch.tensor([.22, .42, .36, .12]) + t*torch.tensor([.48, .16, .14, .34])
        self.hazard_head[0].weight.copy_(torch.cat([w, -w], 1))
        self.hazard_head[0].bias.zero_()
        self.requires_grad_(False)

    @torch.no_grad()
    def evaluate(self, centers, present, contrast):
        x, d = [torch.as_tensor(v, dtype=torch.float32) for v in (centers, contrast)]
        rows = torch.arange(len(x))
        batch = {'master': SimpleNamespace(x=rows)}
        masks = {}
        for i, key in enumerate(LEAVES):
            valid = torch.as_tensor(present[:, i])
            values = x[:, i]
            if i >= 4:
                values = torch.stack([values + d[:, i-4], values - d[:, i-4]], 1)
            batch[key] = SimpleNamespace(x=values, batch=rows, valid=valid)
            masks[key] = valid[:, None]
        return self.forward(batch, masks)

    def forward(self, batch, edge_index_dict: Dict[str, torch.Tensor]):
        device = next(self.parameters()).device
        batch_size = batch['master'].x.size(0)

        x_dict = {}

        # Collect all leaf features and their batch indices for master aggregation
        # This handles patients with missing modalities
        all_leaf_features = []
        all_leaf_batch_indices = []

        # ============================================
        # Encode structured nodes (only if present)
        # ============================================
        if 'clinical_step1' in self.leaf_encoders and 'clinical_step1' in batch:
            x_dict['clinical_step1'] = self.dropout_layer(
                self.activation(self.leaf_encoders['clinical_step1'](batch['clinical_step1'].x))
            )
            all_leaf_features.append(x_dict['clinical_step1'])
            all_leaf_batch_indices.append(batch['clinical_step1'].batch)

        if 'clinical' in self.leaf_encoders and 'clinical' in batch:
            x_dict['clinical'] = self.dropout_layer(
                self.activation(self.leaf_encoders['clinical'](batch['clinical'].x))
            )
            all_leaf_features.append(x_dict['clinical'])
            all_leaf_batch_indices.append(batch['clinical'].batch)

        if 'blood' in self.leaf_encoders and 'blood' in batch:
            x_dict['blood'] = self.dropout_layer(
                self.activation(self.leaf_encoders['blood'](batch['blood'].x))
            )
            all_leaf_features.append(x_dict['blood'])
            all_leaf_batch_indices.append(batch['blood'].batch)

        if 'pathological' in self.leaf_encoders and 'pathological' in batch:
            x_dict['pathological'] = self.dropout_layer(
                self.activation(self.leaf_encoders['pathological'](batch['pathological'].x))
            )
            all_leaf_features.append(x_dict['pathological'])
            all_leaf_batch_indices.append(batch['pathological'].batch)

        # ============================================
        # Encode image nodes (only if present)
        # These can have multiple patches per patient, need pooling
        # Some patients may not have images at all
        # ============================================
        if 'lymph' in self.leaf_encoders and 'lymph' in batch:
            x_dict['lymph'] = self.dropout_layer(
                self.activation(self.leaf_encoders['lymph'](batch['lymph'].x))
            )
            # Pool patches to patient level, then add to master aggregation
            lymph_pooled = x_dict['lymph'].mean(1)
            all_leaf_features.append(lymph_pooled)
            all_leaf_batch_indices.append(batch['lymph'].batch)

        if 'tumor' in self.leaf_encoders and 'tumor' in batch:
            x_dict['tumor'] = self.dropout_layer(
                self.activation(self.leaf_encoders['tumor'](batch['tumor'].x))
            )
            # Pool patches to patient level, then add to master aggregation
            tumor_pooled = x_dict['tumor'].mean(1)
            all_leaf_features.append(tumor_pooled)
            all_leaf_batch_indices.append(batch['tumor'].batch)

        # ============================================
        # Initialize step and master nodes
        # ============================================
        x_dict['step1'] = torch.zeros(batch_size, self.hidden_dim, device=device)
        x_dict['step2'] = torch.zeros(batch_size, self.hidden_dim, device=device)
        x_dict['step3'] = torch.zeros(batch_size, self.hidden_dim, device=device)

        # Master: mean of all available leaf encodings per patient
        # Uses scatter to handle patients with different available modalities
        if all_leaf_features:
            available = torch.cat([batch[k].valid for k in LEAVES])
            all_features = torch.cat(all_leaf_features, dim=0)
            all_indices = torch.cat(all_leaf_batch_indices, dim=0)
            x_dict['master'] = scatter(all_features[available], all_indices[available], dim=0, reduce='mean', dim_size=batch_size)
        else:
            x_dict['master'] = torch.zeros(batch_size, self.hidden_dim, device=device)

        # ============================================
        # Layer 1: Leaves -> Steps
        # ============================================
        x_dict_1 = self.conv1(x_dict, edge_index_dict)
        x_dict_1 = {k: self.dropout_layer(self.activation(v)) for k, v in x_dict_1.items()}

        # ============================================
        # Layer 2: Temporal + Skip + Self-loops
        # ============================================
        x_dict_1_norm = {
            k: self.layer_norms_conv2[k](v) if k in self.layer_norms_conv2 else v
            for k, v in x_dict_1.items()
        }
        x_dict_2_raw = self.conv2(x_dict_1_norm, edge_index_dict)
        x_dict_2 = {
            k: x_dict_1[k] + x_dict_2_raw[k] if k in x_dict_1 else x_dict_2_raw[k]
            for k in x_dict_2_raw.keys()
        }
        x_dict_2 = {k: self.dropout_layer(self.activation(v)) for k, v in x_dict_2.items()}
        x_dict_2['master'] = x_dict['master']

        # ============================================
        # Layer 3: Steps -> Master
        # ============================================
        x_dict_3 = self.conv3(x_dict_2, edge_index_dict)

        states = torch.stack([x_dict_2[k] for k in ('step1', 'step2', 'step3')], 1)
        return states.numpy(), self.hazard_head(x_dict_3['master']).numpy()

    @staticmethod
    def survival(logits):
        logits = torch.as_tensor(logits, dtype=torch.float64)
        hazard_probs = torch.sigmoid(logits)  # [batch_size, num_bins]

        # Compute survival function: S(t) = prod_{j<=t} (1 - h_j)
        # where h_j is the hazard probability at interval j
        survival_probs = torch.cumprod(1 - hazard_probs, dim=1)  # [batch_size, num_bins]
        return survival_probs.numpy()

    # SITE EXTENSIONS
    def harmonize(self, paired, reference, qc_ref, observed, qc, present):
        return observed.copy()

    def calibrate(self, scores, stop, event):
        import numpy as np
        return np.tile([-2.8, 1.0], (10, 1))
