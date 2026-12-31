"""Online linkage of mapped fragments and split-library observations."""
from collections import defaultdict, Counter
from math import exp, log
from families import UMIFilter
from caller import lib, Array
from ctypes import create_string_buffer


def affinity(a,b):
    left, right = a.corrected_exons,b.corrected_exons
    d = abs(left[-1][1]-right[-1][1])
    if d>8 or left[-2][1]!=right[-2][1] or left[-1][0]!=right[-1][0]:
        return -100
    w,u,_ = a.evidence
    v,t,_ = b.evidence
    overlap = sum(exp(w[k]+v[k]) for k in w if k in v)
    common = log(overlap+1e-30)
    if common < -13:
        return -100
    exact = abs(left[0][0]-right[0][0])<=8
    # Less evidence from an endpoint recurrent among unrelated molecules.
    return (common + 3.9*exact - 2.55*lib.distance9(u,t)
            + log((9-d)/5))


def position(m):
    return m.corrected_exons[-1][1]


def fit_offset(group, starts, sample):
    # Robust within-gene library calibration on exact cassette matches.
    from statistics import median
    for m in group:
        w, u, _ = m.evidence
        if len(u) == 9:
            for b in sorted(w):
                if (b,u) in starts and w[b] >= -4:
                    d = position(m) - starts[b,u]
                    if 21 <= d <= 214:
                        sample.append(d)
    return (median(sample), 8.3 + 10 / len(sample)**.5) if sample else (118, 65)


def infer(group, sr, old, calibration):
    rows = [m.evidence for m in group]
    offset, sigma = calibration
    end = sum(map(position, group))/len(rows)
    scores = {b:sum(w.get(b,-17) for w,_,_ in rows)
              for b in set().union(*(w for w,_,_ in rows))}
    top = max(scores,key=lambda b:(scores[b],b))
    best = float('-inf')
    answer = None
    donor = float('-inf')
    donor_key = None
    background = 0.
    packed = b''.join(s+q+bytes([min(37,max(a,0))]) for _,_,(s,q,a) in rows)
    result = (Array*2)()
    keys = create_string_buffer(18)
    args = (Array*5)(0,0,end,offset,sigma)
    for b,score in sorted(scores.items()):
        if score < scores[top]-14:
            continue
        libkeys,counts,abundance = sr.get(b, (b'', None, log(1.5)))
        score += .84*abundance
        background += exp(score)
        args[0],args[1] = score,abundance
        previous = b''.join(sorted(u*n for (tag,u),n in old.items() if b==tag))
        if lib.choose(packed,len(rows),b.encode(),libkeys,counts,len(libkeys)//9,
                      previous,len(previous)//9,args,result,keys):
            if result[0] > best:
                best,answer = result[0],(b,keys.raw[:9])
            if result[1] > donor:
                donor,donor_key = result[1],(b,keys.raw[9:])
    # Independent latent families may compete for the same cassette.
    # Integrate novel sequence uncertainty for the singleton veto.
    clean = max(best, log(max(1.e-50, background))+11.9)
    return answer or (top,b'AAAAAAAAA'), donor-clean, donor_key


class Filter(UMIFilter):
    def __init__(self):
        super().__init__()
        self.history = defaultdict(lambda:defaultdict(list))
        self.assigned = {}
        self.offsets = defaultdict(list)
        self.claims = defaultdict(dict)

    def _construct_umi_dict(self, molecule_list):
        sr = defaultdict(dict)
        for b,u,count in self.short_reads:
            sr[b][u.encode()] = count
        cache = self.history[self.gene]
        bins = defaultdict(list)
        # Grow a latent partition. Only the new observations can be
        # committed, even when a stronger consensus changes the latent call.
        pending = {}
        freq = Counter(n.corrected_exons[-1][1] for bucket in cache.values()
                       for group in bucket for n in group)
        freq.update(n.corrected_exons[-1][1] for n in molecule_list)
        def clarity(m):
            w,u,_ = m.evidence
            return max(w.values()) - abs(len(u)-9)
        ordered = sorted(molecule_list,key=clarity,reverse=True)
        for m in ordered:
            end = m.corrected_exons[-1][1]
            neighbors = sum(freq[i] for i in range(end-8,end+9))
            best = -10.6 + min(4.8,1.45*log(1+neighbors/6))
            hit = None
            for bucket in range((end-8)//9,(end+8)//9+1):
                for group in cache[bucket]:
                    w = max(affinity(m,n) for n in group)
                    if w>best:
                        hit,best = group,w
            if hit is None:
                hit = []
                cache[end//9].append(hit)
            hit.append(m)
            pending[m.read_id] = hit
        start = molecule_list[0].read_id
        starts = {(b,u.encode()):v for (b,u),v in self.fragment_starts.items()}
        for b,libset in sr.items():
            umis = sorted(libset)
            obs = [x for u in umis for x in (libset[u],starts.get((b,u),-1))]
            sr[b] = b''.join(umis),(Array*len(obs))(*obs),log(len(libset)+1.5)
        calibration = fit_offset(molecule_list, starts, self.offsets[self.gene])
        claims = self.claims[self.gene]
        work = []
        for m in ordered:
            group = pending[m.read_id]
            if group[-1] is not m:
                continue
            old = Counter(self.assigned[n.read_id] for n in group if n.read_id < start)
            key, risk, source = infer(group,sr,old,calibration)
            # Recurrent observations with coherent endpoints take priority.
            work.append((group,key,risk,source))

        for group,key,risk,source in sorted(work,key=lambda x:(-len(x[0]),x[2])):
            conflict = claims.get(key)
            reject = len(group)==1 and (
                risk > -.85 or
                (source in claims and risk > -2.0 and source!=key) or
                (conflict is not None and conflict is not group))
            if not reject:
                claims[key] = group
            b,u = key
            for n in group:
                if n.read_id >= start:
                    self.assigned[n.read_id] = key
                    if not reject:
                        bins[b,u.decode()].append(n)
        return {k:sorted(ms,key=lambda m:m.read_id) for k,ms in bins.items()}
