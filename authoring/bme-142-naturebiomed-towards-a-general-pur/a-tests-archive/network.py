"""Extracted regional metrics. See workspace LICENSE."""
import numpy as np

def extract_roi_from_volume(volume_4d, atlas_labels):
    """Extract ROI time series from 4D volume.

    Args:
        volume_4d: numpy array [X, Y, Z, T] or [T, X, Y, Z]
        atlas_labels: numpy array [X, Y, Z] with integer ROI labels

    Returns:
        roi_data: numpy array [num_rois, T]
    """
    if volume_4d.shape[0] == atlas_labels.shape[0]:
        pass  # [X, Y, Z, T]
    elif volume_4d.shape[1:4] == atlas_labels.shape:
        volume_4d = volume_4d.transpose(1, 2, 3, 0)  # [T,X,Y,Z] -> [X,Y,Z,T]
    else:
        raise ValueError(f'Shape mismatch: volume {volume_4d.shape} vs atlas {atlas_labels.shape}')

    unique_labels = np.unique(atlas_labels)
    unique_labels = unique_labels[unique_labels > 0]
    num_frames = volume_4d.shape[-1]

    roi_data = np.zeros((len(unique_labels), num_frames), dtype=np.float32)
    for i, label in enumerate(unique_labels):
        mask = atlas_labels == label
        if np.any(mask):
            roi_data[i] = volume_4d[mask].mean(axis=0)

    return roi_data

def compute_correlation(roi_data):
    corr = np.corrcoef(roi_data)
    return np.nan_to_num(corr, nan=0.0, posinf=1.0, neginf=-1.0)


