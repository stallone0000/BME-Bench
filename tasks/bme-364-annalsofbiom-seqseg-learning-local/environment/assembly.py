# Modified for array-only patches, with tracing and reconstruction extension points.
import operator
import numpy as np


class Segmentation:
    """
    Class to keep track of a global segmentation,
    and update it with new segmentations
    """

    def __init__(self, shape):
        self.assembly = np.zeros(shape, np.float32)
        self.number_updates = np.zeros(shape, np.float32)
        self.n_updates = np.zeros(shape, np.int32)
        self.weighted = True
        self.weight_type = "gaussian"

    def add_segmentation(self,
                         volume_seg,
                         index_extract,
                         size_extract,
                         weight=None):
        """
        Function to add a new segmentation to the global assembly
        Args:
            volume_seg: the new segmentation to add
            index_extract: index for xyz volume extraction
            size_extract: number of voxels to extract in each dim
            weight: weight for the weighted average
        """
        # Load the volumes (probabilistic assembly in float32 on disk)
        np_arr = self.assembly.astype(np.float32, copy=False)
        np_arr_add = volume_seg.astype(np.float32, copy=False)

        # Calculate boundaries
        cut = 0
        edges = np.array(index_extract) + np.array(size_extract) - cut
        index_extract = np.array(index_extract) + cut

        # Keep track of number of updates
        curr_n = self.number_updates[index_extract[2]:edges[2],
                                     index_extract[1]:edges[1],
                                     index_extract[0]:edges[0]]

        # Isolate current subvolume of interest
        curr_sub_section = np_arr[index_extract[2]:edges[2],
                                  index_extract[1]:edges[1],
                                  index_extract[0]:edges[0]]
        np_arr_add = np_arr_add[cut:size_extract[2]-cut,
                                cut:size_extract[1]-cut,
                                cut:size_extract[0]-cut]
        # Find indexes where we need to average predictions
        ind = curr_n > 0
        # Where this is the first update, copy directly
        curr_sub_section[curr_n == 0] = np_arr_add[curr_n == 0]

        if not self.weighted:  # Then we do plain average
            # Update those values, calculating an average
            cn = curr_n[ind].astype(np.float32, copy=False)
            curr_sub_section[ind] = (1.0 / (cn + 1.0)) * (
                np_arr_add[ind] + cn * curr_sub_section[ind])
            # Add to update counter for these voxels
            self.number_updates[index_extract[2]:edges[2],
                                index_extract[1]:edges[1],
                                index_extract[0]:edges[0]] += 1

        else:
            if self.weight_type == 'radius':
                w = np.float32(weight)
                cn = curr_n[ind]
                curr_sub_section[ind] = (1.0 / (cn + w)) * (
                    w * np_arr_add[ind] + cn * curr_sub_section[ind])
                # Add to update weight sum for these voxels
                self.number_updates[index_extract[2]:edges[2],
                                    index_extract[1]:edges[1],
                                    index_extract[0]:edges[0]] += w
                self.n_updates[index_extract[2]:edges[2],
                               index_extract[1]:edges[1],
                               index_extract[0]:edges[0]] += 1

            elif self.weight_type == 'gaussian':
                # now the weight varies with the distance to the center of
                # the volume, and the distance to the border
                weight_array = self.calc_weight_array_gaussian(size_extract)
                # print(f"weight array size: {weight_array.shape},
                # ind size: {ind.shape}")
                # Update those values, calculating an average
                wa = weight_array[ind]
                cn = curr_n[ind]
                curr_sub_section[ind] = (1.0 / (cn + wa)) * (
                    wa * np_arr_add[ind] + cn * curr_sub_section[ind])
                # Add to update weight sum for these voxels
                self.number_updates[index_extract[2]:edges[2],
                                    index_extract[1]:edges[1],
                                    index_extract[0]:edges[0]] += weight_array
                self.n_updates[index_extract[2]:edges[2],
                               index_extract[1]:edges[1],
                               index_extract[0]:edges[0]] += 1

        # Update the global volume
        np_arr[index_extract[2]:edges[2],
               index_extract[1]:edges[1],
               index_extract[0]:edges[0]] = curr_sub_section

        self.assembly = np_arr

    def calc_weight_array_gaussian(self, size_extract):
        """Function to calculate the weight array for
        a gaussian weighted segmentation"""
        std = np.float32(0.5) * np.ones_like(size_extract, dtype=np.float32)
        # create a grid of distances to the center of the volume
        x = np.linspace(
            np.float32(-size_extract[0] / 2),
            np.float32(size_extract[0] / 2),
            size_extract[0], dtype=np.float32)
        y = np.linspace(
            np.float32(-size_extract[1] / 2),
            np.float32(size_extract[1] / 2),
            size_extract[1], dtype=np.float32)
        z = np.linspace(
            np.float32(-size_extract[2] / 2),
            np.float32(size_extract[2] / 2),
            size_extract[2], dtype=np.float32)
        # normalize
        x = x/(size_extract[0]/2)
        y = y/(size_extract[1]/2)
        z = z/(size_extract[2]/2)
        # create a meshgrid
        x, y, z = np.meshgrid(z, y, x)
        # now transpose
        x = x.transpose(1, 0, 2)
        y = y.transpose(1, 0, 2)
        z = z.transpose(1, 0, 2)
        # calculate the weight array
        weight_array = np.exp(np.float32(-0.5) * (
            x ** 2 / std[0] ** 2 + y ** 2 / std[1] ** 2 + z ** 2 / std[2] ** 2
        ))
        # print(f"Max weight: {np.max(weight_array)}")
        # print(f"Min weight: {np.min(weight_array)}")
        return weight_array.astype(np.float32, copy=False)

    def reconstruct(self, tree, patches, meta):
        """Return a corrected probability block for each acquisition."""
        return [block[0] for _, block in patches]

class VesselTree:

    def __init__(self, case, image_file, init_step, pot_branches):
        self.name = case
        self.image = image_file
        self.bifurcations = [0]
        self.branches = [[0]]
        self.steps = [init_step]
        if len(pot_branches) > 1:
            for i in range(len(pot_branches)-1):
                pot_branches[i+1]['connection'] = [0, 0]
        self.potential_branches = pot_branches
        self.caps = []

    def add_step(self, i, step, branch):
        self.steps.append(step)
        self.branches[branch].append(i)

    def add_branch(self, connector, i):
        self.branches.append([connector, i])
        self.bifurcations.append(connector)

    def sort_potential_radius(self):
        self.potential_branches.sort(key=operator.itemgetter('radius'),
                                     reverse=True)

def create_step_dict(old_point,
                     old_radius,
                     new_point,
                     new_radius,
                     angle_change=None):

    step_dict = {}
    step_dict['old point'] = old_point
    step_dict['point'] = new_point
    step_dict['old radius'] = old_radius
    step_dict['tangent'] = (new_point - old_point)/np.linalg.norm(
                                                    new_point - old_point)
    step_dict['radius'] = new_radius
    step_dict['chances'] = 0
    step_dict['seg_file'] = None
    step_dict['img_file'] = None
    step_dict['surf_file'] = None
    step_dict['cent_file'] = None
    step_dict['prob_predicted_vessel'] = None
    step_dict['point_pd'] = None
    step_dict['surface'] = None
    step_dict['centerline'] = None
    step_dict['is_inside'] = False
    step_dict['time'] = None
    step_dict['dice'] = None
    if angle_change:
        step_dict['angle change'] = angle_change

    return step_dict

