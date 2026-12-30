"""Count encoder. See LICENSE for source terms."""
import numpy as np
from types import SimpleNamespace as Sample


class CountsFeatureEncoder:
    """Create a pileup array of counts of observed bases."""

    feature_dtype = np.float32
    normalise = None
    sym_indels = True
    feature_indices = {('', True): [0,1,2,3,8], ('', False): [4,5,6,7,9]}

    def _post_process_pileup(self, counts, positions, region):
        # Normalise produced counts using chosen method.

        start, end = positions['major'][0], positions['major'][-1]
        # TODO investigate off-by-one
        if start != region.start or end + 1 != region.end:
            raise ValueError(
                'Pileup counts do not span requested region, requested {}, '
                'received {}-{}.'.format(region, start, end)
            )

        # find the position index for parent major position of all minor
        # positions
        minor_inds = np.where(positions['minor'] > 0)
        major_pos_at_minor_inds = positions['major'][minor_inds]
        major_ind_at_minor_inds = np.searchsorted(
            positions['major'], major_pos_at_minor_inds, side='left')

        depth = np.sum(counts, axis=1)
        depth[minor_inds] = depth[major_ind_at_minor_inds]

        if self.sym_indels:
            # make indels at ref and non-ref positions symmetric.
            # major columns otherwise have counts of reads with and without a
            # deletion, whilst minor (inserted) columns only have counts of
            # the reads with an isertion.
            # To make ref and non-ref positions symmetric,q
            # fill in counts of reads which don't have insertions
            # i.e. depth_del = depth_major - depth_ins
            for (dt, is_rev), inds in self.feature_indices.items():
                dt_depth = np.sum(counts[:, inds], axis=1)
                featlen_index = 8 if is_rev else\
                    9
                dtype_size = 10
                del_ind =\
                    [x for x in inds if x % dtype_size == featlen_index][0]
                counts[minor_inds, del_ind] =\
                    dt_depth[major_ind_at_minor_inds] - dt_depth[minor_inds]

        if self.normalise == 'total':
            # normalize counts by total depth at major position, since the
            # counts include deletions this is a count of spanning reads
            # max just to avoid div error
            feature_array = counts / np.maximum(1, depth).reshape((-1, 1))
        elif self.normalise == 'fwd_rev':
            # normalize forward and reverse and by dtype
            feature_array = np.empty_like(counts, dtype=self.feature_dtype)
            for (dt, is_rev), inds in self.feature_indices.items():
                dt_depth = np.sum(counts[:, inds], axis=1)
                dt_depth[minor_inds] = dt_depth[major_ind_at_minor_inds]
                # max just to avoid div err
                feature_array[:, inds] = \
                    counts[:, inds] / np.maximum(1, dt_depth).reshape((-1, 1))
        else:
            feature_array = counts
        feature_array = feature_array.astype(self.feature_dtype)

        sample = Sample(
            ref_name=region.ref_name, features=feature_array,
            labels=None, ref_seq=None,
            positions=positions, label_probs=None, depth=depth,
        )
        # self.logger.info('Processed {} (median depth {})'.format(
        #     sample.name, np.median(depth)))
        return sample

    def project(self, sample):
        """Return probabilities for variable columns, packed in sample order."""
        counts = sample.features
        reverse = counts[:, [8, 0, 1, 2, 3]].astype(np.float64)
        forward = counts[:, [9, 4, 5, 6, 7]].astype(np.float64)
        support = 2 * (forward + reverse) + np.minimum(forward, reverse)
        return support / support.sum(axis=1, keepdims=True)
