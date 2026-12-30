# Modified for in-memory 3D masks and nonnegative voxel weights. See LICENCE.
import numpy as np

def is_binary_array(arr: np.ndarray) -> bool:
    allowed_values = {0, 1, 0.0, 1.0, False, True}
    return np.all(np.isin(arr, list(allowed_values)))


def recurrence_coverage(
    recurrence_segmentation: np.ndarray, target_volume: np.ndarray
) -> float:
    """
    Calculate the coverage of tumor recurrence by the treatment plan volume.

    Parameters:
        recurrence_segmentation (np.ndarray): A floating weight array for recurrent tumor.
        target_volume (np.ndarray): A (boolean) NumPy array indicating the area covered by the treatment plan.

    Returns:
        float: The coverage ratio of the treatment plan over the tumor recurrence (0-1.0).
            Returns 1.0 if there is no tumor recurrence.
    """
    if not np.all((recurrence_segmentation >= 0) & np.isfinite(recurrence_segmentation)):
        raise ValueError(
            "weights must be finite and nonnegative"
        )
    if not is_binary_array(target_volume):
        raise ValueError(
            "target_volume values have to be in (True, False, 0, 1, 0.0, 1.0)."
        )
    if recurrence_segmentation.shape != target_volume.shape:
        raise ValueError(
            "Dimension mismatch between recurrence_segmentation and target_volume."
        )

    # If there is no recurrence, return 1
    if np.sum(recurrence_segmentation) <= 0.0:
        return 1

    # Calculate the intersection between the recurrence and the plan
    intersection = recurrence_segmentation * target_volume

    # Calculate the coverage as the ratio of the intersection to the recurrence
    coverage = np.sum(intersection) / np.sum(recurrence_segmentation)
    return coverage

