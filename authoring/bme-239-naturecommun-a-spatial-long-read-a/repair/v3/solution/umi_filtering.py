"""Online linkage of mapped fragments and split-library observations."""
from collections import defaultdict, Counter
from math import exp, log
from families import UMIFilter
from caller import lib, Array
from ctypes import create_string_buffer

from statistics import median


def position(m):
    return m.corrected_exons[-1][1]


def coherent(a, b):
    # Truncation can remove leading junctions. All shared junctions must agree.
    x, y = a.corrected_exons, b.corrected_exons
    return abs(position(a) - position(b)) <= 8 and all(
        x[-i][0] == y[-i][0] and x[-i-1][1] == y[-i-1][1]
        for i in range(1, min(len(x), len(y))))


def affinity(a, b, sr):
    if not coherent(a, b):
        return None
    w, u, _, q = a.evidence
    v, t, _, r = b.evidence
    shared = w.keys() & v.keys()
    overlap = sum(exp(w[k]+v[k]) for k in sorted(shared))
    if overlap < 2e-6:
        return None
    edits = lib.distance9(u, t)
    if edits > 2:
        return None
    if edits and len(u) == len(t) == 9:
        # Two catalog hits or convincing evidence of a second variant
        # despite capture dropout. Quality alone cannot exclude PCR error.
        a_hit = any(w[k] > -4 and u in sr[k] for k in shared)
        b_hit = any(v[k] > -4 and t in sr[k] for k in shared)
        if a_hit and b_hit:
            return None
        if edits == 1:
            i = next(i for i in range(9) if u[i] != t[i])
            if (a_hit and r[i] > 16) or (b_hit and q[i] > 16):
                return None
        differences = [min(q[i], r[i]) for i in range(9) if u[i] != t[i]]
        if len(differences) == edits and min(differences) > 16:
            return None
    return log(overlap) - 3*edits + log(9-abs(position(a)-position(b)))


def fit_offset(group, starts, samples):
    # Collapse amplification copies before estimating between-fragment scatter.
    for m in group:
        w, u, _, _ = m.evidence
        for b in w:
            key = b, u
            if key in starts and w[b] >= -4:
                d = position(m) - starts[key]
                if 21 <= d <= 214:
                    samples[key].append(d)
    widths = [median(values) for values in samples.values()]
    if not widths:
        return 117.5, 55.
    center = median(widths)
    mad = median(abs(x-center) for x in widths)
    # Include uncertainty in the center and guard against tied starts.
    sigma = max(6., min(45., 1.4826*mad))
    return center, (sigma**2 + 400/len(widths))**.5


def neighbor_prior(sr, starts):
    # Estimate enrichment for genuine one-base neighbors. Equal fragment
    # starts suggest that a rare key is a sequencing error in the catalog.
    variants = set()
    for b, catalog in sr.items():
        signatures = {}
        for u in sorted(catalog):
            for i in range(9):
                sig = i, u[:i]+u[i+1:]
                if sig in signatures:
                    t = signatures[sig]
                    if starts.get((b, u)) != starts.get((b, t)):
                        variants.update(((b, u), (b, t)))
                signatures[sig] = u
    rate = (len(variants)+1)/(len(starts)+10)
    return log(100/rate)


def infer(group, sr, old, calibration, cap):
    rows = [m.evidence for m in group]
    offset, sigma = calibration
    end = sum(map(position, group))/len(rows)
    scores = {b:sum(w.get(b,-17) for w,_,_,_ in rows)
              for b in set().union(*(w for w,_,_,_ in rows))}
    top = max(scores,key=lambda b:(scores[b],b))
    best = float('-inf')
    answer = None
    donor = float('-inf')
    donor_key = None
    background = 0.
    packed = b''.join(s+q+bytes([min(37,max(a,0))]) for _,_,(s,q,a),_ in rows)
    result = (Array*2)()
    keys = create_string_buffer(18)
    args = (Array*6)(0,0,end,offset,sigma,cap)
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
        self.offsets = defaultdict(lambda: defaultdict(list))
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
        def clarity(m):
            w, u, _, q = m.evidence
            support = any(u in sr[b] and w[b] > -4 for b in w)
            return support, max(w.values()) - abs(len(u)-9), min(q)
        ordered = sorted(molecule_list,key=clarity,reverse=True)
        for m in ordered:
            end = position(m)
            best = -9
            hit = None
            for bucket in range((end-8)//9,(end+8)//9+1):
                for group in cache[bucket]:
                    scores = [affinity(m, n, sr) for n in group]
                    if None not in scores:
                        score = sum(scores)/len(scores)
                        if score > best:
                            hit,best = group,score
            if hit is None:
                hit = []
                cache[end//9].append(hit)
            hit.append(m)
            pending[m.read_id] = hit
        start = molecule_list[0].read_id
        starts = {(b,u.encode()):v for (b,u),v in self.fragment_starts.items()}
        cap = neighbor_prior(sr, starts)
        for b,libset in list(sr.items()):
            if not libset:
                del sr[b]
                continue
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
            key, risk, source = infer(group,sr,old,calibration,cap)
            # Recurrent observations with coherent endpoints take priority.
            work.append((group,key,risk,source))

        for group,key,risk,source in sorted(work,key=lambda x:(-len(x[0]),x[2])):
            conflict = claims.get(key)
            disputed = conflict and not all(coherent(m,n) for m in group for n in conflict)
            reject = (disputed and len(conflict) >= len(group)) or (
                len(group)==1 and (risk > -.15 or
                (source in claims and risk > -2.0 and source!=key)))
            if not reject:
                claims[key] = group
            b,u = key
            for n in group:
                if n.read_id >= start:
                    self.assigned[n.read_id] = key
                    if not reject:
                        bins[b,u.decode()].append(n)
        return {k:sorted(ms,key=lambda m:m.read_id) for k,ms in bins.items()}
