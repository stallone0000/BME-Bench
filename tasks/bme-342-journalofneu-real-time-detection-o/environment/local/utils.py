from typing import List
import numpy as np

class ZScoreNormalization:
    """
    Normalizes each channel according to predefined means and standard deviations.
    """
    def __init__(self, channel_means: np.ndarray, channel_stds: np.ndarray):
        self.channel_means = channel_means
        self.channel_stds = channel_stds

    def __call__(self, data):
        return (data - self.channel_means) / self.channel_stds

class CommonAverageReferencing:
    """
    Subtract the global average within each electrode grid at each point in time from each electrode channel in that
    particular grid. Specified bad channels will not be included in computing the mean.
    Expects data to be in the form: T x E.
    """
    def __init__(self, exclude_channels: List[int], grids: List[np.ndarray], layout: np.ndarray):
        """
        :param exclude_channels: List of integer values (one-based) indicating which channels have been marked to be
        excluded from being used to be included in computing the global mean (e.g. bad channels)
        :param grids: List of 2D numpy arrays that specify the electrode alignment in each grid
        :param layout: List of integers that map each column in the data array to the channel in the grids list.
                       The first element identifies the first column.
        """
        self.grids = grids
        self.layout = layout

        # Construct the selection masks on where in the data to apply the CAR filtering.
        self.selection_masks_application = [np.isin(layout, grid) for grid in grids]

        # Construct the selection masks on where in the data to compute the global mean.
        self.selection_masks_computation = []
        for grid, mask_appl in zip(self.grids, self.selection_masks_application):
            mask_comp = mask_appl.copy()
            for excluded_channel in exclude_channels:
                if excluded_channel in grid:
                    mask_comp[np.argmax(layout == excluded_channel)] = False

            self.selection_masks_computation.append(mask_comp)

    def __call__(self, data: np.ndarray) -> np.ndarray:
        result = data.copy()
        for mask_comp, mask_appl in zip(self.selection_masks_computation, self.selection_masks_application):
            means_per_time_point = np.mean(data[:, mask_comp], axis=1).reshape((-1, 1))
            means_per_time_point = np.tile(means_per_time_point, reps=(1, np.count_nonzero(mask_appl)))
            result[:, mask_appl] = result[:, mask_appl] - means_per_time_point

        return result

