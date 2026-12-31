# Control 3: Decoupled naive filter (no UMI error correction, no recombinant filtering)
from collections import defaultdict
from families import UMIFilter

class Filter(UMIFilter):
    def _construct_umi_dict(self, molecule_list):
        out = defaultdict(list)
        for m in molecule_list:
            ev = m.evidence
            if ev is None:
                continue
            tag, umi = ev
            if tag is not None and umi is not None:
                out[(tag, umi)].append(m)
        return dict(out)
