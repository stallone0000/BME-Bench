import numpy as np


class Session:
    window_size = 2
    dilation = 5

    def stack_training_data(self, Data, n, num_train_points, training_indices):
        complete_D_train = np.zeros([num_train_points, self.window_size * n])
        for i in range(num_train_points):
            for k in range(self.window_size):
                if i + (k * self.dilation) < len(Data):
                    idx_k = training_indices[i + (k * self.dilation)]
                    complete_D_train[i][k * n:(k + 1) * n] = Data[idx_k][0:n]
        return complete_D_train

    def fit(self, calibration):
        times_series_arr = np.pad(calibration, ((5, 0), (0, 0)))
        time_series_rows_size, time_series_col_size = times_series_arr.shape
        training_indices = np.arange(0, time_series_rows_size - (self.window_size - 1) * self.dilation)
        num_train_points = len(training_indices)

        # Stack the training data
        complete_D_train = self.stack_training_data(times_series_arr, time_series_col_size, num_train_points,
                                                    np.arange(0, time_series_rows_size))

        return self._fit_from_original(complete_D_train)

    # --- editable section ---
    def _fit_from_original(self, stacked):
        return np.zeros(len(stacked), dtype=np.uint8)

    def step(self, frame, inhibited):
        return 0
