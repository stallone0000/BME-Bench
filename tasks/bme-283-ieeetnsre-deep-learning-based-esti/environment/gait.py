import numpy as np
def standardize_3d(x: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    mean = np.asarray(mean, dtype=np.float32)
    scale = np.asarray(scale, dtype=np.float32)
    scale_safe = np.where(scale == 0, 1.0, scale)
    return ((x - mean[None, None, :]) / scale_safe[None, None, :]).astype(np.float32)


def inverse_standardize_3d(x: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    mean = np.asarray(mean, dtype=np.float32)
    scale = np.asarray(scale, dtype=np.float32)
    return (x * scale[None, None, :] + mean[None, None, :]).astype(np.float32)


def build_window_starts(T: int, window: int, stride: int):
    if T <= 0:
        return []
    if T <= window:
        return [0]

    starts = list(range(0, T - window + 1, stride))
    last_start = T - window
    if starts[-1] != last_start:
        starts.append(last_start)
    return starts


def make_padded_window(arr: np.ndarray, start: int, window: int):
    T = arr.shape[0]
    end = start + window
    valid_end = min(end, T)
    valid_len = max(valid_end - start, 0)

    chunk = arr[start:valid_end]
    if valid_len == window:
        return chunk, valid_len

    if valid_len <= 0:
        raise ValueError("Invalid valid_len when building padded window.")

    pad_len = window - valid_len
    pad_block = np.repeat(chunk[-1:, :], pad_len, axis=0)
    return np.concatenate([chunk, pad_block], axis=0), valid_len

def fill_predictions_back(gait_records: dict, window_meta_list: list, pred_windows: np.ndarray):
    for meta, pred_win in zip(window_meta_list, pred_windows):
        gait_id = meta["gait_id"]
        s = int(meta["local_start"])
        e = int(meta["local_end"])
        valid_len = int(meta["valid_len"])
        rec = gait_records[gait_id]

        rec["pred_sum"][s:e, :] += pred_win[:valid_len].astype(np.float32)
        rec["pred_count"][s:e, :] += 1.0


def finalize_predictions(gait_records: dict):
    for rec in gait_records.values():
        pred_sum = np.asarray(rec["pred_sum"], dtype=np.float32)
        pred_count = np.asarray(rec["pred_count"], dtype=np.float32)
        valid = pred_count[:, 0] > 0

        pred_full = np.full_like(pred_sum, np.nan, dtype=np.float32)
        if np.any(valid):
            pred_full[valid, :] = pred_sum[valid, :] / pred_count[valid, :]

        rec["pred_full"] = pred_full
        rec["used_mask"] = valid.astype(bool)


def reconstruct(aligned, prior, lab, forces, lab_prior):
    """Return additive corrections to both prior force traces."""
    return np.zeros_like(prior)
