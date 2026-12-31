# Modified for offline signal recovery. See NOTICE and LICENSE.
import torch
import torch.nn as nn
from typing import Dict
import numpy as np
from pathlib import Path

DEFAULT_TASKS = {
    'binary':         {'num_classes': 2, 'type': 'classification'},
    'coarse':         {'num_classes': 3, 'type': 'classification'},
    'fine':           {'num_classes': 8, 'type': 'classification'},
    'regression':     {'num_classes': 1, 'type': 'regression'},
    'vga_class':      {'num_classes': 5, 'type': 'classification'},
    'vga_regression': {'num_classes': 1, 'type': 'regression'},
    'gender':         {'num_classes': 2, 'type': 'classification'},
    'age':            {'num_classes': 1, 'type': 'regression'},
    'tug':            {'num_classes': 1, 'type': 'regression'},
    'neuro_fine':     {'num_classes': 4, 'type': 'classification'},
}

class TaskHead(nn.Module):
    """Task-specific head for classification or regression."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        output_dim: int = 2,
        task_type: str = 'classification',
        dropout: float = 0.3
    ):
        super().__init__()

        self.task_type = task_type

        self.fc = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim if task_type == 'classification' else 1)
        )

    def forward(self, x):
        return self.fc(x)


class Expert(nn.Module):
    """Single expert network (1D-CNN based)."""

    def __init__(
        self,
        input_channels: int,
        hidden_channels: int = 128,
        output_dim: int = 128,
        dropout: float = 0.3
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(input_channels, hidden_channels, kernel_size=7, padding=3),
            nn.BatchNorm1d(hidden_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_channels, hidden_channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.AdaptiveAvgPool1d(1)
        )
        self.proj = nn.Linear(hidden_channels, output_dim)
        self.output_dim = output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, channels, seq_len) -> (batch, output_dim)"""
        out = self.net(x).squeeze(-1)  # (batch, hidden_channels)
        return self.proj(out)


class GatingNetwork(nn.Module):
    """Task-specific gating network for MMoE."""

    def __init__(self, input_dim: int, num_experts: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(input_dim, num_experts),
            nn.Softmax(dim=-1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, input_dim) -> (batch, num_experts)"""
        return self.gate(x)


class MMoEMTL(nn.Module):
    """
    Multi-gate Mixture-of-Experts for Multi-Task Learning.

    Multiple expert networks are shared across tasks, each task has
    its own gating network to softly select and combine experts.

    """

    def __init__(
        self,
        input_channels: int = 36,
        tasks: Dict[str, Dict] = None,
        num_experts: int = 4,
        expert_hidden: int = 128,
        expert_output_dim: int = 128,
        head_hidden_dim: int = 256,
        dropout: float = 0.3,
        seq_length: int = 200,
        **kwargs
    ):
        super().__init__()
        self.task_configs = tasks or DEFAULT_TASKS
        self.num_experts = num_experts

        # Expert networks
        self.experts = nn.ModuleList([
            Expert(input_channels, expert_hidden, expert_output_dim, dropout)
            for _ in range(num_experts)
        ])

        # Input projection for gating (flatten a summary of the input)
        self.gate_input_proj = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),  # (batch, channels, 1)
        )
        gate_input_dim = input_channels

        # Task-specific gating networks
        self.gates = nn.ModuleDict()
        for task_name in self.task_configs:
            self.gates[task_name] = GatingNetwork(gate_input_dim, num_experts)

        # Task-specific heads
        self.heads = nn.ModuleDict()
        for task_name, task_config in self.task_configs.items():
            self.heads[task_name] = TaskHead(
                input_dim=expert_output_dim,
                hidden_dim=head_hidden_dim,
                output_dim=task_config['num_classes'],
                task_type=task_config['type'],
                dropout=dropout
            )

        self.output_channels = expert_output_dim

    def forward(self, x: torch.Tensor, task: str = None) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, channels)
        """
        # Convert for conv: (batch, channels, seq_len)
        x_conv = x.transpose(1, 2)

        # Get expert outputs: List[(batch, expert_output_dim)]
        expert_outputs = torch.stack(
            [expert(x_conv) for expert in self.experts], dim=1
        )  # (batch, num_experts, expert_output_dim)

        # Gating input
        gate_input = self.gate_input_proj(x_conv).squeeze(-1)  # (batch, channels)

        outputs = {}
        for task_name, task_config in self.task_configs.items():
            if task is not None and task_name != task:
                continue

            # Get gating weights
            gate_weights = self.gates[task_name](gate_input)  # (batch, num_experts)

            # Weighted sum of expert outputs
            # (batch, num_experts, 1) * (batch, num_experts, dim) -> sum -> (batch, dim)
            task_features = (gate_weights.unsqueeze(-1) * expert_outputs).sum(dim=1)

            outputs[task_name] = self.heads[task_name](task_features)

        return outputs


def frozen():
    model = MMoEMTL(head_hidden_dim=64, dropout=0.35)
    data = np.fromfile(Path(__file__).with_name("weights.f32"), dtype="<f4")
    offset = 0
    for value in model.state_dict().values():
        if value.is_floating_point():
            end = offset + value.numel()
            value.copy_(torch.from_numpy(data[offset:end]).view_as(value))
            offset = end
    assert offset == len(data)
    return model.eval()


@torch.inference_mode()
def evaluate(model, stride, signal):
    from normalization import FoldStandardizer
    scaler = FoldStandardizer().fit(stride[None])
    windows = np.stack([signal[i:i+200] for i in range(0, len(signal)-199, 100)])
    x = torch.from_numpy(scaler.transform(windows))
    return {key: y.double().numpy() for key, y in model(x).items()}
