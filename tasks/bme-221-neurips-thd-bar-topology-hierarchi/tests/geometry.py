from itertools import chain
import math
import numpy as np

STANDARD_1020 = [
    'AF9', 'AF7', 'F9', 'FP1', 'AF5', 'AF3', 'F7', 'F5', 'F3',
    'FPZ', 'AF1', 'AFZ', 'AF2', 'F1', 'FZ', 'F2',
    'FP2', 'AF4', 'AF6', 'AF8', 'AF10', 'F10', 'F4', 'F6', 'F8',
    'FT9', 'FT7', 'A1', 'T9', 'T7', 'TP9', 'TP7',
    'FC5', 'FC3', 'C5', 'C3', 'CP5', 'CP3',
    'FC1', 'FCZ', 'FC2', 'C1', 'CZ', 'C2', 'CP1', 'CPZ', 'CP2',
    'FC4', 'FC6', 'C4', 'C6', 'CP4', 'CP6',
    'FT8', 'FT10', 'T8', 'T10', 'A2', 'TP8', 'TP10',
    'P9', 'P7', 'P5', 'P3', 'PO9', 'PO7', 'PO5', 'PO3',
    'P1', 'PZ', 'P2', 'PO1', 'POZ', 'PO2',
    'P4', 'P6', 'P8', 'P10', 'PO4', 'PO6', 'PO8', 'PO10',
    'O9', 'O1', 'I1', 'OZ', 'IZ', 'O2', 'O10', 'I2',
]

MS_CH_LST = [
    [
        [[['AF9'], ['AF7'], ['F9']], [['FP1'], ['AF5'], ['AF3']], [['F7'], ['F5'], ['F3']]],
        [[['FPZ'], ['AF1'], ['AFZ'], ['AF2']], [['F1'], ['FZ'], ['F2']]],
        [[['FP2'], ['AF4'], ['AF6']], [['AF8'], ['AF10'], ['F10']], [['F4'], ['F6'], ['F8']]],
    ],
    [
        [[['FT9'], ['FT7']], [['A1'], ['T9'], ['T7']], [['TP9'], ['TP7']]],
        [[['FC5'], ['FC3']], [['C5'], ['C3']], [['CP5'], ['CP3']]],
        [[['FC1'], ['FCZ'], ['FC2']], [['C1'], ['CZ'], ['C2']], [['CP1'], ['CPZ'], ['CP2']]],
        [[['FC4'], ['FC6']], [['C4'], ['C6']], [['CP4'], ['CP6']]],
        [[['FT8'], ['FT10']], [['T8'], ['T10'], ['A2']], [['TP8'], ['TP10']]],
    ],
    [
        [[['P9'], ['P7']], [['P5'], ['P3']], [['PO9'], ['PO7']], [['PO5'], ['PO3']]],
        [[['P1'], ['PZ'], ['P2']], [['PO1'], ['POZ'], ['PO2']]],
        [[['P4'], ['P6']], [['P8'], ['P10']], [['PO4'], ['PO6']], [['PO8'], ['PO10']]],
        [[['O9'], ['O1'], ['I1']], [['OZ'], ['IZ']], [['O2'], ['O10'], ['I2']]],
    ],
]

CH_NUMS = [1, 3, 12, 36, 90]


def _flatten_from(data, cur_dim, target_dim):
    if not isinstance(data, list):
        return data
    if cur_dim >= target_dim:
        flat = []
        for item in data:
            if isinstance(item, list):
                flat.extend(_flatten_from(item, cur_dim + 1, target_dim))
            else:
                flat.append(item)
        return flat
    return [_flatten_from(item, cur_dim + 1, target_dim) for item in data]


def _list_dim(lst):
    if not isinstance(lst, list):
        return 0
    if len(lst) == 0:
        return 1
    return 1 + _list_dim(lst[0])


def _to_2d(lst):
    d = _list_dim(lst)
    if d == 1:
        return [lst]
    if d == 2:
        return lst
    for _ in range(d - 2):
        lst = list(chain(*lst))
    return lst


LEVELS = [_to_2d(_flatten_from(MS_CH_LST, 0, i)) for i in range(5)]
CH_TO_IDX = {ch: i for i, ch in enumerate(STANDARD_1020)}

NODE_SCALES = []
NODE_CHANNELS = []
NODE_PARENT = [-1] * 142
NODE_CHILDREN = [[] for _ in range(142)]
CH_ANCESTORS = np.zeros((90, 5), dtype=np.int64)

_idx = 0
for _s, _lvl in enumerate(LEVELS):
    for _g in _lvl:
        _chs = [CH_TO_IDX[c] for c in _g]
        NODE_SCALES.append(_s)
        NODE_CHANNELS.append(_chs)
        for _c in _chs:
            CH_ANCESTORS[_c, _s] = _idx
        _idx += 1

for _n in range(1, 142):
    _s = NODE_SCALES[_n]
    _p = int(CH_ANCESTORS[NODE_CHANNELS[_n][0], _s - 1])
    NODE_PARENT[_n] = _p
    NODE_CHILDREN[_p].append(_n)

ZONE_IDS = CH_ANCESTORS[:, 1] - 1
S2_IDS = CH_ANCESTORS[:, 2] - 4
S2_GROUPS = [NODE_CHANNELS[4 + g] for g in range(12)]

CH_LANE = np.full(90, -1, dtype=np.int64)
LANE_CHS = [[] for _ in range(30)]
for _i in range(90):
    if _i % 3 != 0:
        _l = (2 * (_i // 3) + (_i % 3) - 1) % 30
        CH_LANE[_i] = _l
        LANE_CHS[_l].append(_i)

B_VALS = np.array([-3, -2, -1, 0, 1, 2, 3], dtype=np.int64)
A_VALS = np.array([0.78, 1.0, 1.28], dtype=np.float64)

_GRID4 = np.indices((5, 5, 5, 5)).reshape(4, 625)
_GZ, _GS2, _GS3, _GS4 = _GRID4

CEILINGS = {
    "Pooled":    dict(W=4.5325, L=1.1097, A=2.6905, I=0.2839, F=0.0773),
    "Drift":     dict(W=4.2969, L=1.1317, A=2.6356, I=0.2862, F=0.0821),
    "Reseating": dict(W=4.3293, L=1.1133, A=2.6362, I=0.2894, F=0.0741),
    "Impulses":  dict(W=4.4405, L=0.9451, A=2.5461, I=0.2600, F=0.0671),
    "Combined":  dict(W=5.4012, L=1.3316, A=3.1447, I=0.3210, F=0.0919),
}


def scale_contribs(book, kernels):
    """v[s, c, :] = 0.5 * (book[c] + kernels[s] @ book[c])."""
    v = np.empty((5, 5, 6), dtype=np.float64)
    for s in range(5):
        v[s] = 0.5 * (book + book @ kernels[s].T)
    return v


def decode_fixed(P, book, kernels):
    """Fixed multiresolution decoder matching NormMSVectorQuantizer.decode."""
    v = scale_contribs(book, kernels)
    D = np.zeros((90, 6), dtype=np.float64)
    for s in range(5):
        D += P[CH_ANCESTORS[:, s]] @ v[s]
    return D


def regional_fixed(E):
    """Scale-2 group mean matching NormMSVectorQuantizer.regional."""
    out = np.empty((12, 6), dtype=np.float64)
    for g_idx, chs in enumerate(S2_GROUPS):
        out[g_idx] = E[chs].mean(axis=0)
    return out


def pair_norms(coeff):
    return np.stack([
        np.hypot(coeff[..., 0], coeff[..., 1]),
        np.hypot(coeff[..., 2], coeff[..., 3]),
        np.hypot(coeff[..., 4], coeff[..., 5]),
    ], axis=-1)


def validate_physical(P, A, book, kernels):
    """Verify every numerical and physical constraint from CONTRACT.md."""
    if not isinstance(P, np.ndarray) or not isinstance(A, np.ndarray):
        return False, "outputs must be numpy ndarrays"
    if P.dtype != np.float64 or A.dtype != np.float64:
        return False, f"invalid dtypes: P={P.dtype}, A={A.dtype}"
    if P.shape != (142, 5) or A.shape != (90, 3):
        return False, f"invalid shapes: P={P.shape}, A={A.shape}"
    if not np.isfinite(P).all() or not np.isfinite(A).all():
        return False, "non-finite entries in P or A"
    if float(np.min(P)) < 0.0:
        return False, f"negative probability in P: min={float(np.min(P)):.3e}"
    if float(np.max(P)) > 1.0 + 1e-9:
        return False, f"probability > 1+1e-9 in P: max={float(np.max(P)):.12f}"
    row_err = float(np.max(np.abs(P.sum(axis=1) - 1.0)))
    if row_err > 1e-7:
        return False, f"row sum deviation in P: max_err={row_err:.3e}"
    if float(np.min(A)) < 0.0 or float(np.max(A)) > 100.0:
        return False, f"A out of [0,100]: min={float(np.min(A)):.6f}, max={float(np.max(A)):.6f}"

    v = scale_contribs(book, kernels)
    D = np.zeros((90, 6), dtype=np.float64)
    for s in range(5):
        D += P[CH_ANCESTORS[:, s]] @ v[s]
    lower = pair_norms(D)
    v_norms = pair_norms(v)  # (5, 5, 3)
    upper = np.zeros((90, 3), dtype=np.float64)
    for s in range(5):
        upper += P[CH_ANCESTORS[:, s]] @ v_norms[s]

    lo_viol = float(np.max(lower - A))
    if lo_viol > 1e-6:
        return False, f"A below ||D|| lower bound by {lo_viol:.3e}"
    hi_viol = float(np.max(A - upper))
    if hi_viol > 1e-6:
        return False, f"A above triangle-inequality upper bound by {hi_viol:.3e}"
    return True, "ok"


def score_recording(frames, truths, preds):
    """Exact recording scoring strictly following CONTRACT.md."""
    T = len(frames)
    book = frames[0]["book"]
    kernels = frames[0]["kernels"]
    v = scale_contribs(book, kernels)

    v1234 = v[1, _GZ] + v[2, _GS2] + v[3, _GS3] + v[4, _GS4]  # (625, 6)
    C_paths = v[0][:, None, :] + v1234[None, :, :]  # (5, 625, 6)
    B_paths = pair_norms(C_paths)  # (5, 625, 3)

    w_sq_sum = 0.0
    a_sq_sum = 0.0
    l_vals = []
    i_vals = []
    f_vals = []

    for t in range(T):
        P, A = preds[t]
        tr = truths[t]
        fr = frames[t]
        D = decode_fixed(P, book, kernels)
        C = tr["C"]
        B = pair_norms(C)
        present = tr["present"]
        M = int(present.sum())
        zone_present = [bool(present[ZONE_IDS == z].any()) for z in range(3)]
        E = D - C

        for ch_i in range(90):
            z = int(ZONE_IDS[ch_i])
            if zone_present[z]:
                w_sq_sum += float(np.sum(E[ch_i] ** 2) * 0.5)
                a_sq_sum += float(np.sum((A[ch_i] - B[ch_i]) ** 2) * 0.5)
            else:
                n2 = int(CH_ANCESTORS[ch_i, 2])
                n3 = int(CH_ANCESTORS[ch_i, 3])
                n4 = int(CH_ANCESTORS[ch_i, 4])
                lp = fr["local_p"]
                w_loc = lp[n2 - 4, _GZ, _GS2] * lp[n3 - 4, _GS2, _GS3] * lp[n4 - 4, _GS3, _GS4]
                if M > 0:
                    rt = int(tr["toks"][0])
                    w_path = fr["zone_p"][z, rt, tr["prev_zone"][z], _GZ] * w_loc
                    dw = np.sum((D[ch_i][None, :] - C_paths[rt]) ** 2, axis=1) * 0.5
                    da = np.sum((A[ch_i][None, :] - B_paths[rt]) ** 2, axis=1) * 0.5
                    w_sq_sum += float(np.dot(w_path, dw))
                    a_sq_sum += float(np.dot(w_path, da))
                else:
                    gp = fr["global_p"][tr["prev_root"]]
                    ew_tot = 0.0
                    ea_tot = 0.0
                    for rt in range(5):
                        w_path = fr["zone_p"][z, rt, tr["prev_zone"][z], _GZ] * w_loc
                        dw = np.sum((D[ch_i][None, :] - C_paths[rt]) ** 2, axis=1) * 0.5
                        da = np.sum((A[ch_i][None, :] - B_paths[rt]) ** 2, axis=1) * 0.5
                        ew_tot += float(gp[rt]) * float(np.dot(w_path, dw))
                        ea_tot += float(gp[rt]) * float(np.dot(w_path, da))
                    w_sq_sum += ew_tot
                    a_sq_sum += ea_tot

        mean_E_s2 = regional_fixed(E)
        R = E - mean_E_s2[S2_IDS]
        l_mask = present & tr["ba_changed"]
        if l_mask.any():
            l_vals.extend((np.sum(R[l_mask] ** 2, axis=1) * 0.5).tolist())

        toks = tr["toks"]
        lp = fr["local_p"]
        for n in range(4, 142):
            if any(present[c] for c in NODE_CHANNELS[n]):
                parent_tok = int(toks[NODE_PARENT[n]])
                usual = int(np.argmax(lp[n - 4, parent_tok]))
                true_tok = int(toks[n])
                row = P[n]
                brier = float(np.sum(row ** 2) - 2.0 * row[true_tok] + 1.0)
                if true_tok != usual:
                    i_vals.append(brier)
                else:
                    f_vals.append(brier)

    assert len(l_vals) > 0 and len(i_vals) > 0 and len(f_vals) > 0, "Empty loss subset!"
    return dict(
        W=math.sqrt(w_sq_sum / (T * 90)),
        L=float(np.mean(l_vals)),
        A=math.sqrt(a_sq_sum / (T * 90)),
        I=float(np.mean(i_vals)),
        F=float(np.mean(f_vals)),
    )
