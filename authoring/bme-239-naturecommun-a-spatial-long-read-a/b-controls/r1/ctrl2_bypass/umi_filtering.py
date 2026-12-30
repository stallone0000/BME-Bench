"""Control 2 (standalone-bypass): paired with bypass caller."""
from collections import defaultdict
from families import UMIFilter


class Filter(UMIFilter):
    def _construct_umi_dict(self, molecule_list):
        out = defaultdict(list)
        for m in molecule_list:
            if m.evidence is not None:
                out[m.evidence].append(m)
        return dict(out)
