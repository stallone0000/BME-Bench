"""Control 3 (decoupled/static/naive): per-batch stateless exact grouping ignoring short_reads, exons, and cross-batch state."""
from collections import defaultdict
from families import UMIFilter


class Filter(UMIFilter):
    def _construct_umi_dict(self, molecule_list):
        out = defaultdict(list)
        for m in molecule_list:
            if m.evidence is not None:
                out[m.evidence].append(m)
        return dict(out)
