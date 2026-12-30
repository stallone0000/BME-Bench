from itertools import chain

import numpy as np

standard_1020 = [
    'AF9', 'AF7', 'F9', 'FP1', 'AF5', 'AF3', 'F7', 'F5', 'F3', \
    'FPZ', 'AF1', 'AFZ', 'AF2', 'F1', 'FZ', 'F2', \
    'FP2', 'AF4', 'AF6', 'AF8', 'AF10', 'F10', 'F4', 'F6', 'F8', \
    'FT9', 'FT7', 'A1', 'T9', 'T7', 'TP9', 'TP7', \
    'FC5', 'FC3', 'C5', 'C3', 'CP5', 'CP3', \
    'FC1', 'FCZ', 'FC2', 'C1', 'CZ', 'C2','CP1', 'CPZ', 'CP2', \
    'FC4', 'FC6', 'C4', 'C6','CP4', 'CP6', \
    'FT8', 'FT10', 'T8', 'T10', 'A2', 'TP8', 'TP10', \
    'P9', 'P7', 'P5', 'P3', 'PO9', 'PO7', 'PO5', 'PO3', \
    'P1', 'PZ', 'P2', 'PO1', 'POZ', 'PO2', \
    'P4', 'P6', 'P8', 'P10', 'PO4', 'PO6', 'PO8', 'PO10', \
    'O9', 'O1', 'I1', 'OZ', 'IZ', 'O2', 'O10', 'I2'\
]


standard_1020_change = {
    'CB1': 'PO7',
    'CB2': 'PO8',
    'T1': 'T9',
    'T2': 'T10',
    'T3': 'T7',
    'T4': 'T8',
    'T5': 'T9',
    'T6': 'T10',
    'M1': 'TP9',
    'M2': 'TP10',
}

ms_ch_lst = [
    [
        [[['AF9'], ['AF7'], ['F9']], [['FP1'], ['AF5'], ['AF3']], [['F7'], ['F5'], ['F3']],],
        [[['FPZ'], ['AF1'], ['AFZ'], ['AF2']], [['F1'], ['FZ'], ['F2']],],
        [[['FP2'], ['AF4'], ['AF6']], [['AF8'], ['AF10'], ['F10']], [['F4'], ['F6'], ['F8']],],
    ],
    [
        [[['FT9'], ['FT7']], [['A1'], ['T9'], ['T7']], [['TP9'], ['TP7']],],
        [[['FC5'], ['FC3']], [['C5'], ['C3']], [['CP5'], ['CP3']],],
        [[['FC1'], ['FCZ'], ['FC2']], [['C1'], ['CZ'], ['C2']], [['CP1'], ['CPZ'], ['CP2']],],
        [[['FC4'], ['FC6']], [['C4'], ['C6']], [['CP4'], ['CP6']],],
        [[['FT8'], ['FT10']], [['T8'], ['T10'], ['A2']], [['TP8'], ['TP10']],],
    ],
    [
        [[['P9'], ['P7']], [['P5'], ['P3']], [['PO9'], ['PO7']], [['PO5'], ['PO3']],],
        [[['P1'], ['PZ'], ['P2']], [['PO1'], ['POZ'], ['PO2']],],
        [[['P4'], ['P6']], [['P8'], ['P10']], [['PO4'], ['PO6']], [['PO8'], ['PO10']],],
        [[['O9'], ['O1'], ['I1']], [['OZ'], ['IZ']], [['O2'], ['O10'], ['I2']],],
    ],
]

ch_nums = [1, 3, 12, 36, 90]

def flatten_from_dimension(data, current_dim, target_dim):
    """
    Flatten the list starting from `target_dim`.

    Parameters:
    - current_dim: The current depth level, starting from 0.
    - target_dim: The target depth level to retain. Dimensions below this level remain unchanged,
                  while dimensions at and below this level are flattened.
    """

    if not isinstance(data, list):
        return data

    if current_dim >= target_dim:
        flat_list = []
        for item in data:
            if isinstance(item, list):
                flat_list.extend(flatten_from_dimension(item, current_dim + 1, target_dim))
            else:
                flat_list.append(item)
        return flat_list
    else:
        new_list = []
        for item in data:
            new_list.append(flatten_from_dimension(item, current_dim + 1, target_dim))
        return new_list

def cat_lst_to_2dim(lst):
    num_dim = list_dimension(lst)
    if num_dim == 1:
        return [lst]
    elif num_dim == 2:
        return lst
    else:
        for i in range(num_dim-2):
            lst = list(chain(*lst))
        return lst

def list_dimension(lst):
    if not isinstance(lst, list):
        return 0
    if len(lst) == 0:
        return 1
    return 1 + list_dimension(lst[0])

ms_ch_dict = {
    f"ch_lst_scale{i}": cat_lst_to_2dim(flatten_from_dimension(ms_ch_lst, 0, i))
    for i in range(5)
}


def generate_ms_spatial_mask(block_sizes):
    total_size = sum(block_sizes)
    matrix = np.zeros((total_size, total_size), dtype=int)
    current_start = 0
    for size in block_sizes:
        current_end = current_start + size
        matrix[current_start:current_end, current_start:current_end] = 0
        if current_end < total_size:
            matrix[current_end:, :current_end] = 1
        current_start = current_end
    return matrix

