import numpy as np


class SegmentedCloud:

    def __init__(self, seg_volume):
        self.seg_volume = seg_volume
        self.needle_points, self.ilm_points, self.rpe_points = (
            self.__find_first_occurrences(seg_volume)
        )
        self.cleaned_needle_points = None
        self.ilm_inpaint, self.rpe_inpaint = None, None

    def __find_first_occurrences(self, seg_volume, labels=[1, 2, 3]):
        """
        Finds the first occurrences of specified labels in a segmented volume.

        This method searches through a 3D segmented volume to find the first occurrence
        of each specified label along the depth axis (axis 1). It returns the coordinates
        of these occurrences for each label.

        Args:
            seg_volume (np.ndarray): A 3D numpy array representing the segmented volume.
            labels (list, optional): A list of integer labels to search for in the segmented volume.
                                     Defaults to [1, 2, 3].

        Returns:
            tuple: A tuple containing three arrays of coordinates. Each array corresponds to the
                   coordinates of the first occurrences of the respective label in the input list.
                   The coordinates are in the format [row, depth, column].
        """
        output_coordinates = []
        # Make depth contiguous once for all labels. Encode matches as 0 and
        # other voxels as 1 so the first minimum identifies the surface.
        rays = np.ascontiguousarray(seg_volume.transpose(0, 2, 1))
        for value in labels:
            mask = (rays != value).view(np.uint8)
            indexes = np.argmin(mask, axis=2)
            # An absent class gives index zero, reserved for background.
            rows, cols = np.nonzero(indexes)
            # row and column indexes are the same and the idx[row, col] will give the depth value
            coordinates = np.column_stack((rows, indexes[rows, cols], cols))
            output_coordinates.append(coordinates)

        return output_coordinates[0], output_coordinates[1], output_coordinates[2]

    def __get_depth_map(self, seg_index):
        """Create a depth map for the given segmentation index.

        Args:
            seg_index (int): 2 for ilm, 3 for rpe. Pixel value of the segmentation in the segmentation volume.

        Raises:
            ValueError: Invalid segmentation index (anything other than 2 or 3).

        Returns:
            numpy.array: Array with the top down depth map of the given segmentation index.
        """
        z_dim, _, x_dim = self.seg_volume.shape
        depth_map = np.zeros((z_dim, x_dim))
        if seg_index == 2:
            layer_points = self.ilm_points
        elif seg_index == 3:
            layer_points = self.rpe_points
        else:
            raise ValueError("Invalid segmentation index")
        depth_map[layer_points[:, 0], layer_points[:, 2]] = layer_points[:, 1]
        return depth_map

    def depth_map(self, label):
        return self.__get_depth_map(label)


class DepthCalculator:
    def calculate_needle_tip_depth(
        self, needle_tip_coords, inpainted_ilm, inpainted_rpe
    ):
        needle_tip_depth = needle_tip_coords[1]
        ilm_depth = inpainted_ilm[needle_tip_coords[0], needle_tip_coords[2]]
        rpe_depth = inpainted_rpe[needle_tip_coords[0], needle_tip_coords[2]]
        ilm_rpe_distance = rpe_depth - ilm_depth
        needle_tip_depth_relative = needle_tip_depth - ilm_depth
        needle_tip_depth_relative_percentage = (
            needle_tip_depth_relative / ilm_rpe_distance
        )
        return (
            needle_tip_depth,
            needle_tip_depth_relative,
            needle_tip_depth_relative_percentage,
            (ilm_depth, rpe_depth),
        )
