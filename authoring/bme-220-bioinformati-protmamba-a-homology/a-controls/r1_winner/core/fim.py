# Modified excerpt with deterministic span schedules.
from .utils import MASK_TO_ID, AA_TO_ID
import numpy as np

class SegmentBatch(object):
    def __init__(self,
                 max_patches=5,
                 mask_fraction=0.2,
                 always_mask=False,
                 mask_tokens=MASK_TO_ID,
                 eos_token=AA_TO_ID["<eos>"],
                 add_position_ids=False,
                 troubleshoot=False):
        """
        This class is designed to concatenate sequences based on different scrambling strategies.
        It takes a list of sequences, tuples indicating the start and end indices of each sequence,
        an optional number of patches to sample, and a scrambling strategy as inputs.
        """
        self.troubleshoot = troubleshoot
        self.max_patches = max_patches
        self.mask_fraction = mask_fraction
        self.mask_tokens = mask_tokens
        assert len(
            self.mask_tokens) >= self.max_patches, "Number of mask tokens must be bigger than max number of patches."
        self.eos_token = eos_token
        self.add_position_ids = add_position_ids
        self.always_mask = always_mask

    def apply(self, sequences, tuples):
        """
        This function concatenates the sequences scrambling each one according to the scrambling strategy.
        """
        input_ids, position_ids = [], []
        for t in tuples:
            seq, pos = self.fim(sequences, t)
            input_ids.extend(seq)
            if self.add_position_ids:
                position_ids.extend(pos)
        if self.add_position_ids:
            return input_ids, position_ids
        return input_ids, None

class SpanBatch(SegmentBatch):
    def __init__(self,
                 max_patches=5,
                 mask_fraction=0.2,
                 always_mask=False,
                 mask_tokens=MASK_TO_ID,
                 eos_token=AA_TO_ID["<eos>"],
                 add_position_ids=False,
                 troubleshoot=False):
        super().__init__(max_patches, mask_fraction, always_mask, mask_tokens, eos_token, add_position_ids, troubleshoot)

    def fim(self, sequences, t):
        regions = self.windows[t[0]]
        u, v, a, b = self.split_sequences(sequences, t, regions)
        return u + v, a + b

    def split_sequences(self, sequences, t, masked_tuples):
        """
        This function splits the sequences into unmasked and masked parts based on the given tuples.
        Args:
            t (tuple): The start and end index of each sequence.
            masked_tuples (list): A list of tuples specifying the indices for masked regions.
        Returns:
            unmasked_parts (list): The unmasked parts of the sequences interleaved with mask_tokens.
            masked_parts (list): The masked parts of the sequences interleaved with mask_tokens.
        """
        unmasked_parts, masked_parts = [], []
        unmasked_positions, masked_positions = [], []
        position_ids = None
        start, end = t
        if self.add_position_ids:
            position_ids = np.arange(start, end) - start
        for i, region in enumerate(masked_tuples):
            mask_token = self.mask_tokens[f"<mask-{i + 1}>"]
            unmasked_parts.extend(sequences[start:region[0]])
            unmasked_parts.append(mask_token)
            masked_parts.append(mask_token)
            masked_parts.extend(sequences[region[0]:region[1]])
            if self.add_position_ids:
                unmasked_positions.extend(position_ids[start-t[0]:region[0]-t[0]])
                unmasked_positions.append(position_ids[region[0]-t[0]])
                masked_positions.append(position_ids[region[0]-t[0]])
                masked_positions.extend(position_ids[region[0]-t[0]:region[1]-t[0]])

            start = region[1]
        unmasked_parts.extend(sequences[start:end])
        if self.add_position_ids:
            unmasked_positions.extend(position_ids[start-t[0]:end-t[0]])
        if len(masked_tuples) > 0:
            unmasked_parts.append(self.eos_token)
            if self.add_position_ids:
                unmasked_positions.append(0)
        return unmasked_parts, masked_parts, unmasked_positions, masked_positions


def pack(rows, spans):
    """Return token IDs and original positions as contiguous int64 vectors."""
    from . import utils

    tokens = utils.tokenizer(rows, concatenate=False)
    batch = SpanBatch(add_position_ids=True)
    batch.windows = {}
    raw = []
    bounds = []
    for row, intervals in zip(tokens, spans):
        start = len(raw)
        raw.extend(row.tolist())
        bounds.append((start, len(raw)))
        batch.windows[start] = [
            (start + 1 + int(a), start + 1 + int(b)) for a, b in intervals
        ]
    ids, positions = batch.apply(raw, bounds)
    return np.ascontiguousarray(ids, dtype=np.int64), np.ascontiguousarray(positions, dtype=np.int64)
