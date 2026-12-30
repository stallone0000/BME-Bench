"""Control 3: Decoupled static attention-mass selection + log-mass bias heuristic."""
COMPILER_BODY = """        import torch
        k = panel.capacity
        with torch.no_grad():
            dense = panel.model(panel.tokens)
            a1 = dense["attention_map_1"].mean(dim=(0, 2))  # [3, N]
            a2 = dense["attention_map_2"].mean(dim=(0, 2))  # [3, N]
            score = a1.mean(dim=0) + a2.mean(dim=0)
            score = score.clone()
            score[0] = 1e9
            ids = torch.sort(torch.topk(score, k).indices)[0].to(torch.int64)
            # Static decoupled log-mass reweighting per layer and head
            b1 = torch.log(a1[:, ids].clamp_min(1e-8))
            b2 = torch.log(a2[:, ids].clamp_min(1e-8))
            b1 = (b1 - b1.mean(dim=-1, keepdim=True)).clamp(-5.0, 5.0)
            b2 = (b2 - b2.mean(dim=-1, keepdim=True)).clamp(-5.0, 5.0)
            bias = torch.stack([b1, b2], dim=0).to(torch.float64)
        return (ids, bias)
"""
