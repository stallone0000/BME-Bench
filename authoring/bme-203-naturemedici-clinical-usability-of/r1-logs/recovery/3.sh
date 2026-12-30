cp att_mil.py /tmp/panel-original.py
python3 - <<'PY'
from pathlib import Path
path = Path("att_mil.py")
prefix = path.read_bytes().split(b"    # PANEL EXTENSION\n")[0]
path.write_bytes(prefix + b"    # PANEL EXTENSION\n")
PY
cat >> att_mil.py <<'EOF'
    def audit(self, x, mask, months, death, dcr):
        if torch.get_num_threads() > 2:
            torch.set_num_threads(2)

        means, _ = self.encode_all(x)
        embeddings = torch.stack(means, dim=1)
        options = torch.arange(8)[:, None]
        optional_bits = torch.tensor([1, 2, 4])
        subsets = torch.cat(
            (torch.ones(8, 1, dtype=torch.bool), (options & optional_bits) != 0),
            dim=1,
        )
        subset_masks = mask.unsqueeze(0) & subsets.unsqueeze(1)
        attention_logits = self._masked_attention_scores(
            embeddings, mask, apply_softmax=False
        )
        subset_logits = attention_logits.unsqueeze(0).masked_fill(
            ~subset_masks.unsqueeze(-1), -torch.inf
        )
        weights = torch.softmax(subset_logits / self.temperature, dim=2)
        pooled = (weights * embeddings.unsqueeze(0)).sum(dim=2)
        raw = self.head(pooled.flatten(0, 1)).reshape(8, len(mask), 4)
        outputs = torch.cat((raw[..., :3].sigmoid(), raw[..., 3:]), dim=-1)
        probabilities = outputs[7, :, :3]
        hazard = outputs[7, :, 3]
        z = pooled[7, :, :3]

        landmarks = months.new_tensor([6, 24])
        survived = months[:, None] >= landmarks
        event = death == 1
        observed = torch.cat((dcr[:, None], survived.to(dcr.dtype)), dim=1)
        residual = probabilities - observed
        residual[:, 1:].masked_fill_(~(survived | event[:, None]), 0)
        intercept_and_z = torch.cat((torch.ones_like(z[:, :1]), z), dim=1)
        calibration = residual.unsqueeze(-1) * intercept_and_z.unsqueeze(1)

        # Columns index distinct death times, with all rows tied at a time at risk.
        times, death_counts = months[event].unique(return_counts=True)
        at_risk = months[:, None] >= times
        log_risk = hazard[:, None].expand_as(at_risk).masked_fill(~at_risk, -torch.inf)
        risk = torch.softmax(log_risk, dim=0)
        risk_mean = risk.T @ z
        at_death = event[:, None] & (months[:, None] == times)
        coefficient = risk * death_counts - at_death.to(risk.dtype)
        band = torch.bucketize(times, months.new_tensor([6, 12, 24]))
        bands = (band[:, None] == torch.arange(4)).to(z.dtype)
        survival = (
            coefficient.unsqueeze(-1) * (z[:, None, :] - risk_mean.unsqueeze(0))
        ).transpose(1, 2) @ bands
        survival = survival.transpose(1, 2)

        decoded = self.decode_all(means)
        errors = []
        for source in range(4):
            for target in range(4):
                if source != target:
                    error = (decoded[target][:, source] - x[target]).square().mean(dim=1)
                    errors.append(error.masked_fill(~(mask[:, source] & mask[:, target]), 0))
        reconstruction = torch.stack(errors, dim=1)

        contributions = []
        for bit in (1, 2, 4):
            # The empty and full predecessor sets each occur in two orders.
            other = [option for option in (1, 2, 4) if option != bit]
            before = [0, *other, sum(other)]
            after = [subset | bit for subset in before]
            marginal = outputs[after] - outputs[before]
            contributions.append((2 * marginal[0] + marginal[1] + marginal[2]
                                  + 2 * marginal[3]) / 6)
        dependence = torch.stack(contributions, dim=1).masked_fill(
            ~mask[:, 1:, None], 0
        )

        return torch.stack((calibration.flatten(1), survival.flatten(1),
                            reconstruction, dependence.flatten(1)), dim=1)

    def allocate(self, scores, mask, pairs):
        from panel_allocation import allocate_panel

        return allocate_panel(scores, mask, pairs)
EOF
cat > panel_allocation.py <<'EOF'
"""Scale the paired audit differences and call the CPU orientation search."""

import ctypes
from pathlib import Path

import torch


_solve = ctypes.CDLL(str(Path(__file__).with_name("panel_search.so"))).panel_search
_solve.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 3
_solve.restype = None


def allocate_panel(scores, mask, pairs):
    if len(pairs) == 0:
        return torch.empty(0, dtype=torch.int64)
    codes = (mask[:, 1:] * torch.tensor([1, 2, 4])).sum(dim=1)[pairs]
    differences = (scores[pairs[:, 0]] - scores[pairs[:, 1]]).flatten(1)
    left, right = torch.nn.functional.one_hot(codes, 8).unbind(dim=1)
    incidence = (left - right).to(scores.dtype)
    basis, singular_values, _ = torch.linalg.svd(incidence, full_matrices=False)
    basis = basis[:, singular_values > singular_values.max() * (len(pairs) * torch.finfo(scores.dtype).eps)]
    residual = differences - basis @ (basis.T @ differences)

    scales = residual.square().sum(dim=0)
    survival_scales = scales[12:24].reshape(4, 3)
    survival_floor = 0.4 * survival_scales.mean(dim=0)
    survival_scales.copy_(torch.maximum(survival_scales, survival_floor))
    normalized = (residual / scales.clamp_min_(1e-16).sqrt()).contiguous()
    result = torch.empty(len(pairs), dtype=torch.int64)
    _solve(len(pairs), normalized.data_ptr(), codes.contiguous().data_ptr(), result.data_ptr())
    return result
EOF
