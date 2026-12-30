"""Sparse time/check and network expert banks."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class MoELayer_time(nn.Module):
    """Mixture of Experts layer to replace standard FFN in Transformer

    Key Features:
    - Dynamic routing via gating network
    - Sparse activation (only top-k experts per token)
    - Load balancing through expert diversity

    Args:
        d_model: Hidden dimension size (input/output dimension)
        d_ff: Expert's internal feed-forward dimension
        num_experts: Total number of experts in the pool
        k: Number of experts to activate per token (k < num_experts)
    """

    def __init__(self, d_model, d_ff, num_experts=200, k=1):
        super().__init__()
        self.num_experts = num_experts
        self.k = k

        # Expert pool: Each expert is an independent FFN
        self.experts_check = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_ff),  # Expansion
                nn.GELU(),  # Activation
                nn.Linear(d_ff, d_model)  # Compression
            ) for _ in range(2)
        ])
        self.experts_times= nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_ff),  # Expansion
                nn.GELU(),  # Activation
                nn.Linear(d_ff, d_model)  # Compression
            ) for _ in range(num_experts)
        ])

        # Gating network to determine expert weights
        self.gate_check = nn.Linear(d_model, 2)
        self.gate_time = nn.Linear(d_model, num_experts)
    def forward(self, x):
        """Forward pass with sparse expert activation

        Args:
            x: Input tensor of shape [batch_size, seq_len, d_model]

        Returns:
            Processed tensor of same shape as input
        """
        batch_size, seq_len, _ = x.shape

        # Flatten batch and sequence dimensions
        flat_x = x.view(-1, x.size(-1))  # [batch*seq, d_model]

        # Compute gating scores (logits)
        gate_logits_check = self.gate_check(flat_x)  # [batch*seq, num_experts]
        gates_times = self.gate_time(flat_x)
        # Convert to probabilities via softmax
        gate_probs_check = F.softmax(gate_logits_check, dim=-1)  # [batch*seq, num_experts]
        gate_probs_times = F.softmax(gates_times, dim=-1)
        # Select top-k experts for each token
        topk_probs_check, topk_indices_check = torch.topk(gate_probs_check, 1, dim=-1)  # both [batch*seq, k]
        topk_probs_times, topk_indices_times= torch.topk(gate_probs_times, 1, dim=-1)  # both [batch*seq, k]
        # Normalize top-k probabilities
        topk_probs_check = topk_probs_check / topk_probs_check.sum(dim=-1, keepdim=True)  # [batch*seq, k]
        topk_probs_times= topk_probs_times/ topk_probs_times.sum(dim=-1, keepdim=True)  # [batch*seq, k]
        # Initialize output tensor
        out_check = torch.zeros_like(flat_x)  # [batch*seq, d_model]
        out_times = torch.zeros_like(flat_x)  # [batch*seq, d_model]
        # Sparse computation: Only process activated experts
        for expert_id, expert in enumerate(self.experts_check):
            # Create mask for tokens selecting current expert
            expert_mask = (topk_indices_check == expert_id).any(dim=-1)  # [batch*seq]

            if expert_mask.any():
                # Get probability weights for current expert
                prob = topk_probs_check[expert_mask,
                (topk_indices_check[expert_mask] == expert_id).nonzero()[:, 1]]

                # Compute and weight expert outputs
                expert_out = expert(flat_x[expert_mask])
                out_check[expert_mask] += expert_out * prob.unsqueeze(-1)
        for expert_id, expert in enumerate(self.experts_times):
            # Create mask for tokens selecting current expert
            expert_mask = (topk_indices_times == expert_id).any(dim=-1)  # [batch*seq]

            if expert_mask.any():
                # Get probability weights for current expert
                prob = topk_probs_times[expert_mask,
                (topk_indices_times[expert_mask] == expert_id).nonzero()[:, 1]]

                # Compute and weight expert outputs
                expert_out = expert(flat_x[expert_mask])
                out_times[expert_mask] += expert_out * prob.unsqueeze(-1)
        out = out_times + out_check
        # sim =

        # Restore original shape
        return out.view(batch_size, seq_len, -1)

class MoELayer(nn.Module):
    """Mixture of Experts layer to replace standard FFN in Transformer

    Key Features:
    - Dynamic routing via gating network
    - Sparse activation (only top-k experts per token)
    - Load balancing through expert diversity

    Args:
        d_model: Hidden dimension size (input/output dimension)
        d_ff: Expert's internal feed-forward dimension
        num_experts: Total number of experts in the pool
        k: Number of experts to activate per token (k < num_experts)
    """

    def __init__(self, d_model, d_ff, num_experts=6, k=1):
        super().__init__()
        self.num_experts = num_experts
        self.k = k

        # Expert pool: Each expert is an independent FFN
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_ff),  # Expansion
                nn.GELU(),  # Activation
                nn.Linear(d_ff, d_model)  # Compression
            ) for _ in range(num_experts)
        ])
        # Gating network to determine expert weights
        self.gate = nn.Linear(d_model, num_experts)
    def forward(self, x):
        """Forward pass with sparse expert activation

        Args:
            x: Input tensor of shape [batch_size, seq_len, d_model]

        Returns:
            Processed tensor of same shape as input
        """
        batch_size, seq_len, _ = x.shape

        # Flatten batch and sequence dimensions
        flat_x = x.view(-1, x.size(-1))  # [batch*seq, d_model]

        # Compute gating scores (logits)
        gate_logits = self.gate(flat_x)  # [batch*seq, num_experts]
        # Convert to probabilities via softmax
        gate_probs = F.softmax(gate_logits, dim=-1)  # [batch*seq, num_experts]
        # Select top-k experts for each token
        topk_probs, topk_indices  = torch.topk(gate_probs, 1, dim=-1)  # both [batch*seq, k]
        # Normalize top-k probabilities
        topk_probs  = topk_probs / topk_probs.sum(dim=-1, keepdim=True)  # [batch*seq, k]
        # Initialize output tensor
        out  = torch.zeros_like(flat_x)  # [batch*seq, d_model]
        # Sparse computation: Only process activated experts
        for expert_id, expert in enumerate(self.experts ):
            # Create mask for tokens selecting current expert
            expert_mask = (topk_indices == expert_id).any(dim=-1)  # [batch*seq]

            if expert_mask.any():
                # Get probability weights for current expert
                prob = topk_probs [expert_mask,
                (topk_indices[expert_mask] == expert_id).nonzero()[:, 1]]

                # Compute and weight expert outputs
                expert_out = expert(flat_x[expert_mask])
                out [expert_mask] += expert_out * prob.unsqueeze(-1)
        out =  out
        # sim =

        # Restore original shape
        return out.view(batch_size, seq_len, -1)
# modified
