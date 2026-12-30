"""Haploid consensus decoder. See LICENSE for source terms."""
import numpy as np


class HaploidLabelScheme:
    symbols = '*ACGT'

    @staticmethod
    def _phred(err, cap=70.0):
        """Calculate phred quality score.

        :param err: float, error probability
        :param cap: float, maximum q score (prevent inf)

        :returns: float, phred quality score
        """
        # clip to the cap value (we tried float.tiny but that still
        # gave issues)
        # RuntimeWarning: divide by zero encountered in log10
        err = np.clip(err, 10 ** (-cap / 10.0), 1)
        q = -10 * np.log10(err)
        return np.minimum(q, cap)

    def decode_consensus(
            self, sample, with_gaps=False, dtype=None, with_qualities=False):
        """Convert network output to consensus sequence by argmax decoding.

        :param sample: Sample
        :param with_gaps: include gap ("*") characters in output.

        :returns: str, consensus sequence, optionally: qualities
        """
        # most probable class
        mp = np.argmax(sample.label_probs, -1)
        if with_qualities:
            probs = np.take_along_axis(
                sample.label_probs, np.expand_dims(mp, -1), -1).squeeze(-1)
        if not with_gaps:
            gap = self.symbols.index('*')
            mask = mp != gap
            mp = mp[mask]
        if dtype is None:
            # special case for singleton label
            decode = np.array([ord(x) for x in self.symbols], dtype='u1')
            seq = decode[mp]
            seq = np.frombuffer(seq, dtype='S1').tobytes().decode()
        else:
            decode = np.fromiter(self.symbols, dtype=dtype)
            seq = decode[mp]
        if with_qualities:
            if not with_gaps:
                probs = probs[mask]
            qual_string = (
                self._phred(1 - probs).astype('u1') + 33).tobytes().decode()
            return seq, qual_string
        return seq

    def compress(self, gapped, confidence, depths, k):
        """Return the diagnostic tensor and retained row indices."""
        from depth_audit import compress

        return compress(gapped, confidence, depths, k)
