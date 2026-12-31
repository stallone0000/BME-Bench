# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Modified: single-query contour tokens, stable ranking, warm start and policy hooks.
import torch
import torch.nn.functional as F
import numpy as np

# BEGIN EDIT

def rank(t, phase, features, hint, history, scores):
    return scores


def eviction(t, phase, contours, logit, history, similarity):
    return similarity, logit

# END EDIT


def unpack(f, p, q):
    return int(p[0,0,0,0]), float(p[0,1,0,0]), f[0,:,:,0].numpy().copy(), float(q)


def snapshot(bank):
    return [unpack(f,p,q) for f,p,q,_ in bank]


def select_memory_by_similarity_and_iou(memory_bank_list, current_vision_feats, batch_size, device, t, phase, features, hint):
    # Unpack all elements at once using zip
    memory_list, memory_pos_list, iou_scores_list, backbone_features_list = zip(*[(elem[0].to(device), elem[1].to(device), elem[2].to(device), elem[3].to(device)) for elem in memory_bank_list])

    # Stack backbone features and IoU scores for similarity computation
    backbone_features = torch.stack(backbone_features_list, dim=0)  # [N, feature_dim]
    iou_logits = torch.stack(iou_scores_list, dim=0)  # [N]

    # Prepare current features for similarity - already flattened
    # current_vision_feats: [HW, B, C] -> [B, HW*C]
    current_features = current_vision_feats.permute(1, 0, 2).reshape(batch_size, -1)

    # Compute similarity directly on flattened features
    backbone_features_norm = F.normalize(backbone_features, p=2, dim=1)
    current_features_norm = F.normalize(current_features, p=2, dim=1)

    # Similarity computation: [B, D] @ [D, N] -> [B, N]
    similarity_scores = torch.mm(current_features_norm, backbone_features_norm.t()).clamp(min=0)

    # Process IoU scores
    iou_scores = torch.sigmoid(iou_logits)

    # Combine scores
    combined_scores = similarity_scores + iou_scores.unsqueeze(0)
    scores = rank(t, phase, features.copy(), hint.copy(), snapshot(memory_bank_list),
                  combined_scores[0].numpy().copy())
    scores = torch.tensor(np.asarray(scores), dtype=torch.float64)
    assert scores.shape == (len(memory_bank_list),) and scores.isfinite().all()
    sampled_indices = scores.argsort(descending=True, stable=True)[:3][None]
    # Efficient batch selection using advanced indexing
    # Stack all memories and positions first (only once)
    all_memories = torch.cat(memory_list, dim=0)  # [N, C, H, W]
    all_pos_embeds = torch.cat(memory_pos_list, dim=0)  # [N, C, H, W]

    # Use advanced indexing to select memories for all batches at once
    # sampled_indices: [B, k] -> flatten to [B*k]
    flat_indices = sampled_indices.flatten()

    # Select memories: [N, C, H, W] -> [B*k, C, H, W]
    selected_memories = all_memories[flat_indices]
    selected_pos_embeds = all_pos_embeds[flat_indices]

    # Reshape to final format
    # [B*k, C, H, W] -> [B*k, C, H*W] -> [B*k, H*W, C] -> [B, k, H*W, C]
    B, k = sampled_indices.shape
    C, H, W = selected_memories.shape[1:]
    HW = H * W

    selected_memories = selected_memories.flatten(2).transpose(1, 2).reshape(B, k, HW, C)
    selected_pos_embeds = selected_pos_embeds.flatten(2).transpose(1, 2).reshape(B, k, HW, C)

    # Final reshape: [B, k, HW, C] -> [HW*k, B, C]
    memory = selected_memories.permute(2, 0, 1, 3).reshape(HW * k, B, C)
    memory_pos = selected_pos_embeds.permute(2, 0, 1, 3).reshape(HW * k, B, C)

    return memory, memory_pos, sampled_indices


def update_memory_bank(memory_bank_list, maskmem_features, maskmem_pos_enc, ious, backbone_features, device):
    """
    Update memory bank by replacing similar memories with new ones that have higher IoU scores.

    Args:
        memory_bank_list: List of memory bank elements to update in-place
        maskmem_features: New memory features of shape [B, C, H, W]
        maskmem_pos_enc: New memory position encodings of shape [B, C, H, W]
        ious: IoU scores of shape [B, 1]
        backbone_features: Backbone features of shape [B, C, H, W]
        device: tensor device

    Returns:
        memory_bank_list: Updated memory bank list
    """
    # Convert to appropriate dtype and device
    maskmem_features = maskmem_features.to(torch.float32).to(device=device, non_blocking=True)
    maskmem_pos_enc = maskmem_pos_enc.to(torch.float32).to(device=device, non_blocking=True)

    # Process each batch
    for batch in range(maskmem_features.size(0)):
        if len(memory_bank_list) < 8:
            memory_bank_list.append([maskmem_features, maskmem_pos_enc, ious[0,0],
                                     backbone_features.reshape(-1)])
            continue
        # Extract and flatten current memory bank features
        memory_bank_maskmem_features_flatten = torch.stack([elem[0].reshape(-1) for elem in memory_bank_list])

        # Normalize for similarity computation
        memory_bank_maskmem_features_norm = F.normalize(memory_bank_maskmem_features_flatten, p=2, dim=1)

        # Normalize new feature
        new_feature_norm = F.normalize(maskmem_features[batch].reshape(-1), p=2, dim=0)

        # Compute similarity between new feature and all memories
        similarity_scores = torch.mm(memory_bank_maskmem_features_norm, new_feature_norm.unsqueeze(1)).squeeze()

        t, phase, contours, logit = unpack(maskmem_features, maskmem_pos_enc, ious[0,0])
        priority, bid = eviction(t, phase, contours, logit, snapshot(memory_bank_list),
                                 similarity_scores.numpy().copy())
        similarity_scores = torch.tensor(np.asarray(priority), dtype=torch.float64)
        assert similarity_scores.shape == (8,) and similarity_scores.isfinite().all()
        assert np.isfinite(float(bid))
        # Find the most similar memory to the new feature
        max_similarity_index = torch.argmax(similarity_scores)

        # Replace if new memory has better IoU
        if float(bid) > float(memory_bank_list[max_similarity_index][2]):
            memory_bank_list.pop(max_similarity_index)
            memory_bank_list.append([
                maskmem_features[batch].unsqueeze(0).detach(),
                maskmem_pos_enc[batch].unsqueeze(0).detach(),
                ious[batch, 0].detach(),
                backbone_features[batch].reshape(-1).detach()
            ])

    return memory_bank_list
