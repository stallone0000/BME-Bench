from families import UMIFilter
from collections import defaultdict
class Filter(UMIFilter):
    def _construct_umi_dict(self,molecule_list):
        groups=defaultdict(list)
        for m in molecule_list:
            groups[m.evidence].append(m)
        return groups
