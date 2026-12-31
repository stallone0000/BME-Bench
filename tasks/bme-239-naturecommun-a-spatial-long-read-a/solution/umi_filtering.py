"""Online linkage of mapped fragments and split-library observations."""
from collections import defaultdict, Counter
from ctypes import create_string_buffer
from math import exp, log
from statistics import median

from caller import lib, Array
from families import UMIFilter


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
        a_hit = any(w[k] > -4 and u in sr.get(k, ()) for k in shared)
        b_hit = any(v[k] > -4 and t in sr.get(k, ()) for k in shared)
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
    # With little evidence of enrichment, allow a stronger correction prior.
    return log(100 / rate) + log(max(1., .12 / rate))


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


class Catalog:
    """A gene's fixed fragment observations, also packed for native scoring."""

    def __init__(self, fragments, starts):
        self.starts = {(b, u.encode()): v for (b, u), v in starts.items()}
        self.counts = defaultdict(dict)
        for b, u, count in fragments:
            self.counts[b][u.encode()] = count
        self.cap = neighbor_prior(self.counts, self.starts)
        self.packed = {}
        for b, counts in self.counts.items():
            umis = sorted(counts)
            obs = [x for u in umis for x in (counts[u], self.starts.get((b, u), -1))]
            self.packed[b] = b"".join(umis), (Array * len(obs))(*obs), log(len(umis) + 1.5)


def partition(molecules, cache, sr):
    """Require pairwise compatibility, then rank by mean affinity."""
    def clarity(m):
        w, u, _, q = m.evidence
        support = any(u in sr.get(b, ()) and w[b] > -4 for b in w)
        return support, max(w.values()) - abs(len(u) - 9), min(q)

    touched = []
    start = molecules[0].read_id
    for m in sorted(molecules, key=clarity, reverse=True):
        end = position(m)
        best = -9
        hit = None
        for bucket in range((end - 8) // 9, (end + 8) // 9 + 1):
            for group in cache.get(bucket, ()):
                total = 0.
                for other in group:
                    score = affinity(m, other, sr)
                    if score is None:
                        break
                    total += score
                else:
                    score = total / len(group)
                    if score > best:
                        hit, best = group, score
        if hit is None:
            hit = []
            cache[end // 9].append(hit)
        if not hit or hit[-1].read_id < start:
            touched.append(hit)
        hit.append(m)
    return touched


class Filter(UMIFilter):
    def __init__(self):
        super().__init__()
        self.catalogs = {}
        self.history = defaultdict(lambda: defaultdict(list))
        self.assigned = {}
        self.offsets = defaultdict(lambda: defaultdict(list))
        self.claims = defaultdict(dict)

    def _construct_umi_dict(self, molecule_list):
        if self.gene not in self.catalogs:
            self.catalogs[self.gene] = Catalog(self.short_reads, self.fragment_starts)
        catalog = self.catalogs[self.gene]
        calibration = fit_offset(molecule_list, catalog.starts, self.offsets[self.gene])
        groups = partition(molecule_list, self.history[self.gene], catalog.counts)
        start = molecule_list[0].read_id
        work = []
        for group in groups:
            old = Counter(self.assigned[n.read_id] for n in group if n.read_id < start)
            key, risk, source = infer(group, catalog.packed, old, calibration, catalog.cap)
            work.append((group, key, risk, source))

        # Resolve competing inserts before committing this batch. Earlier
        # calls stand even if a stronger consensus emerges at a later epoch.
        claims = self.claims[self.gene]
        bins = defaultdict(list)
        for group, key, risk, source in sorted(work, key=lambda x: (-len(x[0]), x[2])):
            conflict = claims.get(key)
            disputed = conflict is not None and conflict is not group and any(
                not coherent(m, n) for m in group for n in conflict
            )
            suspect = risk > -.15 or (source in claims and source != key and risk > -2.)
            # A singleton outside the catalog with an invalid suffix
            # or a demonstrably erroneous base has no reliable consensus.
            b, u = key
            if len(group) == 1 and u not in catalog.counts.get(b, ()):
                _, obs, _, quality = group[0].evidence
                suspect |= min(quality) < 9 or (len(obs) == 9 and b"T" in obs[7:])
            reject = (disputed and len(conflict) >= len(group)) or (len(group) == 1 and suspect)
            if not reject:
                claims[key] = group
            for n in group:
                if n.read_id >= start:
                    self.assigned[n.read_id] = key
                    if not reject:
                        bins[b, u.decode()].append(n)
        return {k: sorted(ms, key=lambda m: m.read_id) for k, ms in bins.items()}
