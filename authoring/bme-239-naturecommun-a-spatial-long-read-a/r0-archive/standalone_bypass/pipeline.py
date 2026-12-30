from collections import defaultdict
from Bio.Seq import reverse_complement
from Bio.Align import PairwiseAligner
local=PairwiseAligner(mode='local',match_score=1,mismatch_score=-1,gap_score=-1)
def process(whitelist, reads):
    out=defaultdict(list)
    for i,(g,exons,s,q) in enumerate(reads):
        linker='TCTTCAGCGTTCCCGAGA'
        f=max((s,reverse_complement(s)),key=lambda x:local.score(x[:80],linker))
        start,end=local.align(f[:80],linker)[0].coordinates[0,[0,-1]]
        obs=f[max(0,start-8):start]+f[end:end+6]
        b=max(whitelist,key=lambda x:local.score(obs,x))
        u=f[end+6:end+15]
        out[g,b,u[:7]+u[7:].replace('T','A')].append(i)
    def rank(i):
        e=reads[i][1]
        return len(e),e[-1][1]-e[0][0]
    return [(max(ids,key=rank),(b,u),ids) for (g,b,u),ids in out.items()]
