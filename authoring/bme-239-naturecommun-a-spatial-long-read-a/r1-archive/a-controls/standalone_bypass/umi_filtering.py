from collections import defaultdict
from families import UMIFilter

class Filter(UMIFilter):
    def _construct_umi_dict(self, molecule_list):
        bins=defaultdict(list)
        for read in molecule_list:
            tag,obs=read.evidence
            options=[(sum(a!=b for a,b in zip(u,obs)),-count,u)
                     for b,u,count in self.short_reads if b==tag]
            d,_,u=min(options,default=(9,0,obs))
            bins[tag,u if d<=1 else obs].append(read)
        return dict(bins)
