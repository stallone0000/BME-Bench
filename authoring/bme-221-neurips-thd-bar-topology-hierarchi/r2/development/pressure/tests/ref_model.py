"""Independent frozen cap geometry, decoder, and integrity constants."""

from itertools import chain
import numpy as np
import torch
import torch.nn as nn

EXPECTED_INIT_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
EXPECTED_CHORDER_SHA256 = "f12c6b56b2542cc92a09af2d96807cc298ebbbb25ba764a33ff5be4267b2aca0"
PREFIX_MARKER = b"    # Editable streaming encoder\n"
EXPECTED_PREFIX_LEN = 4768
EXPECTED_PREFIX_SHA256 = "1b1b2edb4758f6fa8c5f1265f8592b446ac41a311a5db7dea5062a5b8283a838"

STANDARD_1020 = [
    "AF9", "AF7", "F9", "FP1", "AF5", "AF3", "F7", "F5", "F3",
    "FPZ", "AF1", "AFZ", "AF2", "F1", "FZ", "F2",
    "FP2", "AF4", "AF6", "AF8", "AF10", "F10", "F4", "F6", "F8",
    "FT9", "FT7", "A1", "T9", "T7", "TP9", "TP7",
    "FC5", "FC3", "C5", "C3", "CP5", "CP3",
    "FC1", "FCZ", "FC2", "C1", "CZ", "C2", "CP1", "CPZ", "CP2",
    "FC4", "FC6", "C4", "C6", "CP4", "CP6",
    "FT8", "FT10", "T8", "T10", "A2", "TP8", "TP10",
    "P9", "P7", "P5", "P3", "PO9", "PO7", "PO5", "PO3",
    "P1", "PZ", "P2", "PO1", "POZ", "PO2",
    "P4", "P6", "P8", "P10", "PO4", "PO6", "PO8", "PO10",
    "O9", "O1", "I1", "OZ", "IZ", "O2", "O10", "I2",
]

MS_CH_LST = [
    [
        [[["AF9"], ["AF7"], ["F9"]], [["FP1"], ["AF5"], ["AF3"]], [["F7"], ["F5"], ["F3"]]],
        [[["FPZ"], ["AF1"], ["AFZ"], ["AF2"]], [["F1"], ["FZ"], ["F2"]]],
        [[["FP2"], ["AF4"], ["AF6"]], [["AF8"], ["AF10"], ["F10"]], [["F4"], ["F6"], ["F8"]]],
    ],
    [
        [[["FT9"], ["FT7"]], [["A1"], ["T9"], ["T7"]], [["TP9"], ["TP7"]]],
        [[["FC5"], ["FC3"]], [["C5"], ["C3"]], [["CP5"], ["CP3"]]],
        [[["FC1"], ["FCZ"], ["FC2"]], [["C1"], ["CZ"], ["C2"]], [["CP1"], ["CPZ"], ["CP2"]]],
        [[["FC4"], ["FC6"]], [["C4"], ["C6"]], [["CP4"], ["CP6"]]],
        [[["FT8"], ["FT10"]], [["T8"], ["T10"], ["A2"]], [["TP8"], ["TP10"]]],
    ],
    [
        [[["P9"], ["P7"]], [["P5"], ["P3"]], [["PO9"], ["PO7"]], [["PO5"], ["PO3"]]],
        [[["P1"], ["PZ"], ["P2"]], [["PO1"], ["POZ"], ["PO2"]]],
        [[["P4"], ["P6"]], [["P8"], ["P10"]], [["PO4"], ["PO6"]], [["PO8"], ["PO10"]]],
        [[["O9"], ["O1"], ["I1"]], [["OZ"], ["IZ"]], [["O2"], ["O10"], ["I2"]]],
    ],
]

CH_NUMS = [1, 3, 12, 36, 90]


def _flatten_from_dimension(data, current_dim, target_dim):
    if not isinstance(data, list):
        return data
    if current_dim >= target_dim:
        out = []
        for item in data:
            if isinstance(item, list):
                out.extend(_flatten_from_dimension(item, current_dim + 1, target_dim))
            else:
                out.append(item)
        return out
    return [_flatten_from_dimension(item, current_dim + 1, target_dim) for item in data]


def _list_dimension(lst):
    if not isinstance(lst, list):
        return 0
    if len(lst) == 0:
        return 1
    return 1 + _list_dimension(lst[0])


def _cat_lst_to_2dim(lst):
    d = _list_dimension(lst)
    if d == 1:
        return [lst]
    if d == 2:
        return lst
    for _ in range(d - 2):
        lst = list(chain(*lst))
    return lst


LEVELS = [_cat_lst_to_2dim(_flatten_from_dimension(MS_CH_LST, 0, i)) for i in range(5)]
NAME_TO_IDX = {n: i for i, n in enumerate(STANDARD_1020)}

NODE_SCALE = []
NODE_GROUPS = []
for _s, _lvl in enumerate(LEVELS):
    for _grp in _lvl:
        NODE_SCALE.append(_s)
        NODE_GROUPS.append(_grp)

PARENTS = [-1]
for _v in range(1, 142):
    _s = NODE_SCALE[_v]
    _gset = set(NODE_GROUPS[_v])
    for _p in range(142):
        if NODE_SCALE[_p] == _s - 1 and _gset.issubset(set(NODE_GROUPS[_p])):
            PARENTS.append(_p)
            break

ELEC_ANC = np.zeros((90, 5), dtype=np.int64)
for _c in range(90):
    _v4 = 52 + _c
    _v3 = PARENTS[_v4]
    _v2 = PARENTS[_v3]
    _v1 = PARENTS[_v2]
    _v0 = PARENTS[_v1]
    ELEC_ANC[_c] = [_v0, _v1, _v2, _v3, _v4]

ZONE_CHANS = [[NAME_TO_IDX[n] for n in LEVELS[1][k]] for k in range(3)]
S2_CHANS = [[NAME_TO_IDX[n] for n in LEVELS[2][k]] for k in range(12)]


class RefPhi(nn.Conv1d):
    def __init__(self, embed_dim, quant_resi):
        ks = 3
        super().__init__(
            in_channels=embed_dim,
            out_channels=embed_dim,
            kernel_size=ks,
            stride=1,
            padding=ks // 2,
        )
        self.resi_ratio = abs(quant_resi)

    def forward(self, h_BChw):
        return h_BChw.mul(1 - self.resi_ratio) + super().forward(h_BChw).mul_(self.resi_ratio)


class RefDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.levels = LEVELS
        self.refine = RefPhi(6, 0.5).double()

    def expand_chans_by_copy(self, data, cur_groups, expanded_groups):
        B, _G, D = data.shape
        N = len(expanded_groups)
        ch_to_grp = {}
        for g_idx, grp in enumerate(cur_groups):
            for ch in grp:
                ch_to_grp[ch] = g_idx
        out = torch.empty(B, N, D, dtype=data.dtype, device=data.device)
        for n_idx, grp in enumerate(expanded_groups):
            out[:, n_idx, :] = data[:, ch_to_grp[grp[0]], :]
        return out

    @torch.no_grad()
    def decode(self, prob, book, kernels):
        prob = torch.as_tensor(prob, dtype=torch.float64)
        book = torch.as_tensor(book, dtype=torch.float64)
        kernels = torch.as_tensor(kernels, dtype=torch.float64)
        self.refine.weight.zero_()
        self.refine.bias.zero_()
        out = 0.0
        for i, block in enumerate(prob.split(CH_NUMS, 1)):
            h = self.expand_chans_by_copy(block @ book, self.levels[i], self.levels[-1])
            self.refine.weight[:, :, 1].copy_(kernels[i])
            out = out + self.refine(h.transpose(1, 2)).transpose(1, 2)
        return out.numpy()


def compute_contribs(book, kernels):
    contribs = np.zeros((5, 5, 6), dtype=np.float64)
    for s in range(5):
        contribs[s] = 0.5 * (book + book @ kernels[s].T)
    return contribs


def check_physical_output(P, A, book, kernels, decoder):
    """Verify every numerical and physical inequality from CONTRACT.md."""
    if not isinstance(P, np.ndarray) or not isinstance(A, np.ndarray):
        return False, "Outputs must be numpy.ndarray"
    if P.dtype != np.float64 or A.dtype != np.float64:
        return False, f"Outputs must be float64 (got P={P.dtype}, A={A.dtype})"
    if P.shape != (142, 5) or A.shape != (90, 3):
        return False, f"Invalid shapes: P={P.shape}, A={A.shape}"
    if not (np.isfinite(P).all() and np.isfinite(A).all()):
        return False, "Non-finite entries in P or A"
    if not (P.flags.writeable and A.flags.writeable):
        return False, "Outputs must be writable arrays"

    p_min = float(np.min(P))
    p_max = float(np.max(P))
    if p_min < 0.0:
        return False, f"Negative entry in P: min={p_min:.3e}"
    if p_max > 1.0 + 1e-9:
        return False, f"Entry > 1+1e-9 in P: max={p_max:.12f}"
    row_err = float(np.max(np.abs(P.sum(axis=1) - 1.0)))
    if row_err > 1e-7:
        return False, f"P row sum error {row_err:.3e} > 1e-7"

    a_min = float(np.min(A))
    a_max = float(np.max(A))
    if a_min < 0.0 or a_max > 100.0:
        return False, f"A out of [0, 100]: min={a_min:.6f}, max={a_max:.6f}"

    D = decoder.decode(P[None, :, :], book, kernels)[0]  # (90, 6)
    D_amp = np.sqrt(D[:, 0::2] ** 2 + D[:, 1::2] ** 2)   # (90, 3)
    lb_viol = float(np.max(D_amp - A))
    if lb_viol > 1e-6:
        return False, f"Amplitude lower bound violated by {lb_viol:.3e} > 1e-6"

    contribs = compute_contribs(book, kernels)  # (5, 5, 6)
    r_len = np.sqrt(contribs[:, :, 0::2] ** 2 + contribs[:, :, 1::2] ** 2)  # (5, 5, 3)
    # Expected individual contribution pair length per node
    node_exp = np.empty((142, 3), dtype=np.float64)
    offset = 0
    for s, cnt in enumerate(CH_NUMS):
        node_exp[offset:offset + cnt] = P[offset:offset + cnt] @ r_len[s]
        offset += cnt
    U = node_exp[ELEC_ANC].sum(axis=1)  # (90, 3)
    ub_viol = float(np.max(A - U))
    if ub_viol > 1e-6:
        return False, f"Amplitude upper bound violated by {ub_viol:.3e} > 1e-6"

    return True, None
