import re
from collections import defaultdict
import numpy as np

predefined_channels = ['FP1', 'FPZ', 'FP2', 'AF3', 'AF4', 'F7', 'F5', 'F3', 'F1', 'FZ', 'F2', 'F4', 'F6', 'F8', 'FT7',
                       'FC5', 'FC3', 'FC1', 'FCZ', 'FC2', 'FC4', 'FC6', 'FT8', 'T7', 'C5', 'C3', 'C1', 'CZ', 'C2', 'C4',
                       'C6', 'T8', 'TP7', 'CP5', 'CP3', 'CP1', 'CPZ', 'CP2', 'CP4', 'CP6', 'TP8', 'P7', 'P5', 'P3', 'P1',
                       'PZ', 'P2', 'P4', 'P6', 'P8', 'PO7', 'PO5', 'PO3', 'POZ', 'PO4', 'PO6', 'PO8', 'O1', 'OZ', 'O2']


# === Parse channel names like AF7 → ('AF', 7)
def parse_channel_number(ch):
    match = re.match(r'([A-Za-z]+)([0-9]+|z)', ch)
    if match:
        return match.groups()
    return ch.upper(), 'z'

# === Build channel metadata
def build_channel_metadata(predefined_channels):
    channel_names = []
    number_indices = []
    channel_ids = []
    channel_to_index = {ch.upper(): i for i, ch in enumerate(predefined_channels)}

    for ch in predefined_channels:
        ch = ch.upper()
        name, num = parse_channel_number(ch)
        channel_names.append(name)
        number_indices.append(int(num) if num.isdigit() else -1)
        channel_ids.append(channel_to_index[ch])

    return channel_names, number_indices, channel_ids

# === Build groupings by name and odd/even index (excluding 'Z' channels)
def group_channels_by_name_and_parity(channel_names, number_indices, predefined_channels):
    grouped = defaultdict(list)
    for idx, (name, num) in enumerate(zip(channel_names, number_indices)):
        if num == -1:  # skip 'Z' channels for grouping
            continue
        elif num % 2 == 0:
            grouped[(name, 'R')].append(idx)
        else:
            grouped[(name, 'L')].append(idx)

    ordered_groups = []
    seen = set()
    for ch in predefined_channels:
        name, num = parse_channel_number(ch.upper())
        if num.lower() == 'z':
            continue  # skip Z channels
        for gtype in ['L', 'R']:
            key = (name, gtype)
            if key in grouped and key not in seen:
                ordered_groups.append((f"{name}-{gtype}", grouped[key]))
                seen.add(key)

    return ordered_groups

def align_eeg(eeg_array, channel_names, predefined_channels, group_list, pad=False):
    """
    Args:
        eeg_array: numpy.array (C_sub, T)
        channel_names: List[str] — current EEG channel names
        predefined_channels: List[str] — full 60-channel list
        group_list: List[Tuple[str, List[int]]] — group name + indices
        pad: whether to do zero padding or not

    Returns:
        Array of shape (C, T + 2) if pad == True else Array of shape (C, 2)
    """
    channel_idx_map = {ch: i for i, ch in enumerate(predefined_channels)}

    # Build lookup from channel index to group index
    channel_to_group_idx = {}
    for gid, (_, ch_indices) in enumerate(group_list):
        for ch_idx in ch_indices:
            channel_to_group_idx[ch_idx] = gid

    C = len(predefined_channels)
    T = eeg_array.shape[-1]
    if pad:
        padded = np.zeros((C, T+2), dtype=eeg_array.dtype)

    ch_idxs, group_idxs = [], []
    for i, ch in enumerate(channel_names):
        ch = ch.upper()
        assert ch in channel_idx_map, "The channel {} is not in the pre-defined channels!".format(ch)
        ch_idx = channel_idx_map.get(ch, -1)
        group_idx = channel_to_group_idx.get(ch_idx, -1)
        name, num = parse_channel_number(ch)
        if num.lower() == 'z':
            group_idx = -1  # set region index to 0 later
        ch_idxs.append(ch_idx)
        group_idxs.append(group_idx)
        if pad:
            padded[ch_idx, :T] = eeg_array[i]
            padded[ch_idx, T] = ch_idx + 1  # +1 to avoid conflict between index 0 and the padded 0s.
            padded[ch_idx, T + 1] = group_idx + 1 if group_idx >= 0 else 0
    if pad:
        return padded
    else:
        group_idxs = np.array(group_idxs)
        ch_idxs = np.array(ch_idxs)
        ch_idxs += 1 # +1 to keep consistency with the padded version
        group_idxs += 1
        chan_info = np.stack((ch_idxs, group_idxs), axis=1)  # (C_sub, 2)
        return chan_info

def channel_mask(predefined_list, regions, except_channels=None):
    regions = [l.upper() for l in regions]  # make case-insensitive
    except_channels = set([ch.upper() for ch in (except_channels or [])])  # case-insensitive set
    mask = []
    for channel in predefined_list:
        ch_upper = channel.upper()
        if ch_upper in except_channels:
            mask.append(0)
        else:
            mask.append(int(any(letter in ch_upper for letter in regions)))
    return mask
