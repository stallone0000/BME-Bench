# step 10
cat > tag_alignment.c <<'EOF'
#include <stdint.h>
#include <string.h>

#define W 93
#define P 52
#define N (-12000)
#define T 22
static const char primer[] = "TACACGACGCTCTTCCGATCT";
static const char linker[] = "TCTTCAGCGTTCCCGAGA";
static const char dna[] = "ACGT";

static int max(int a, int b) { return a > b ? a : b; }

typedef struct {
    int match[W], mismatch[W], ins[W];
    int base[W];
} Obs;

static void observe(Obs *o, const char *seq, const uint8_t *q) {
    for (int j=0; j<W-1; j++) {
        o->base[j] = (int)(strchr(dna, seq[j])-dna);
        o->match[j] = q[j] < 9 ? -58 : 10;
        o->mismatch[j] = q[j] < 9 ? -18 : q[j] <= 16 ? -28 : -80;
        o->ins[j] = q[j] < 9 ? -20 : q[j] <= 15 ? -30 : -83;
    }
}

static int emission(const Obs *o, int j, int b) {
    return b == o->base[j] ? o->match[j] : o->mismatch[j];
}

static int unknown(const Obs *o, int j, int restricted) {
    return max(o->mismatch[j], restricted && o->base[j]==3 ? N : o->match[j]);
}

static void advance(const Obs *o, const int *prev, int *next, int base,
                    int lo, int hi, int truncate) {
    if (lo == 0) {
        next[0] = truncate ? max(prev[0]-28, 0) : prev[0]-28;
        lo++;
    }
    for (int j=lo; j<=hi; j++) {
        int score = base < 0 ? unknown(o,j-1,base==-2) : emission(o,j-1,base);
        next[j] = max(max(prev[j-1]+score,prev[j]-28),next[j-1]+o->ins[j-1]);
    }
}

static void reverse(const Obs *o, const int *prev, int *next, int base) {
    next[W-1] = prev[W-1]-28;
    for (int j=W-2; j>=0; j--) {
        int score = base < 0 ? unknown(o,j,base==-2) : emission(o,j,base);
        next[j] = max(max(prev[j+1]+score,prev[j]-28),next[j+1]+o->ins[j]);
    }
}

static int code(char b) { return (int)(strchr(dna,b)-dna); }

static void clear(int *row) {
    for (int j=0; j<W; j++) row[j]=N;
}

static int decode(const Obs *o, const int *prefix, const int *tail, char *out) {
    int dp[10][W];
    memcpy(dp[0], prefix, sizeof(dp[0]));
    for (int i=1;i<=9;i++)
        advance(o,dp[i-1],dp[i],i>=8 ? -2 : -1,0,W-1,0);
    int best=N, end=0;
    for (int j=0;j<W;j++) {
        int s=dp[9][j]+tail[j];
        if (s>best) { best=s; end=j; }
    }
    int j=end;
    for (int i=9;i>0;) {
        if (j>0 && dp[i][j]==dp[i-1][j-1]+unknown(o,j-1,i>=8)) {
            out[i-1] = dna[o->base[j-1]];
            if (i>=8 && out[i-1]=='T') out[i-1]='A';
            if (o->match[j-1]<0) out[i-1] += 'a'-'A';
            i--; j--;
        } else if (j==0 || dp[i][j]==dp[i-1][j]-28) {
            out[--i]='n';
        } else {
            j--;
        }
    }
    out[9]=j;
    out[10]=end;
    return best;
}

void align_tags(const char *seq, const uint8_t *q, const char *tags, int count,
                int16_t *prefixes, int16_t *tails, int16_t *scores, char *calls) {
    Obs o;
    observe(&o,seq,q);
    int f[P+1][W], b[P+1][W], right[10][W], row[2][W];
    int tmpl[P];
    for (int i=0; i<20; i++) tmpl[i]=code(primer[i]);
    for (int i=20; i<28; i++) tmpl[i]=-1;
    for (int i=28; i<46; i++) tmpl[i]=code(linker[i]);
    for (int i=46; i<P; i++) tmpl[i]=-1;

    memset(row[0],0,sizeof(row[0]));
    for (int i=1;i<=T;i++) reverse(&o,row[(i-1)%2],row[i%2],3);
    for (int j=0;j<W;j++) tails[j]=row[T%2][j];
    memcpy(right[9],row[T%2],sizeof(row[0]));
    for (int i=8;i>=0;i--) reverse(&o,right[i+1],right[i],i>=7 ? -2 : -1);
    memcpy(b[P],right[0],sizeof(row[0]));
    for (int i=P-1;i>=20;i--) reverse(&o,b[i+1],b[i],tmpl[i]);

    clear(f[0]);
    f[0][0]=0;
    for (int j=1;j<W;j++) f[0][j]=f[0][j-1]+o.ins[j-1];
    for (int i=1;i<=P;i++) advance(&o,f[i-1],f[i],tmpl[i-1],0,W-1,i<=28);
    int best=N;
    for (int j=0;j<W;j++) best=max(best,f[P][j]+b[P][j]);
    int lo[P+1],hi[P+1];
    for (int i=21;i<=P;i++) {
        lo[i]=W-1; hi[i]=0;
        for (int j=0;j<W;j++)
            if (f[i][j]+b[i][j]>=best-205) {
                if (j<lo[i]) lo[i]=j;
                hi[i]=j;
            }
        if (lo[i]>0) lo[i]--;
        if (hi[i]<W-1) hi[i]++;
    }
    int candidates[128], global=N;
    for (int k=0;k<count;k++) {
        const char *tag=tags+k*14;
        memcpy(row[0],f[20],sizeof(row[0]));
        for (int i=21;i<=P;i++) {
            int *next=row[i%2];
            clear(next);
            int base = i<=28 ? code(tag[i-21]) : i<=46 ? tmpl[i-1] : code(tag[i-39]);
            advance(&o,row[(i-1)%2],next,base,lo[i],hi[i],i<=28);
        }
        int *end=row[P%2], score=N;
        for (int j=0;j<W;j++) {
            prefixes[k*W+j]=end[j];
            score=max(score,end[j]+b[P][j]);
        }
        candidates[k]=score;
        global=max(global,score);
        scores[k]=score;
    }
    for (int k=0;k<count;k++) {
        char *out=calls+11*k;
        if (candidates[k]<global-145) { out[0]=0; continue; }
        for (int j=0;j<W;j++) row[0][j]=prefixes[k*W+j];
        for (int j=0;j<W;j++) row[1][j]=tails[j];
        scores[k]=decode(&o,row[0],row[1],out);
    }
}

void score_umis(const char *seq, const uint8_t *q, const int16_t *pref,
                const int16_t *tail, const char *umis, int count,
                int lo, int hi, int16_t *scores) {
    Obs o;
    observe(&o,seq,q);
    int dp[10][W];
    const char *previous=NULL;
    for (int j=lo;j<=hi;j++) dp[0][j]=pref[j];
    for (int k=0;k<count;k++) {
        const char *u=umis+9*k;
        int i=0;
        if (previous) while(i<9 && u[i]==previous[i]) i++;
        for (;i<9;i++) {
            dp[i+1][lo-1]=N;
            advance(&o,dp[i],dp[i+1],code(u[i]),lo,hi,0);
        }
        int best=N;
        for (int j=lo;j<=hi;j++) best=max(best,dp[9][j]+tail[j]);
        scores[k]=best;
        previous=u;
    }
}
EOF
# step 11
sed -i 's/#define W 93/#define W 104/;s/code(linker\[i\])/code(linker[i-28])/;s/dp\[i+1\]\[lo-1\]=N;/if (lo) dp[i+1][lo-1]=N;/' tag_alignment.c
cat > caller.py <<'EOF'
"""Quality-aware alignment of the split tag, UMI and poly-T tail."""
from array import array
from ctypes import CDLL, POINTER, c_char_p, c_int, c_int16
from dataclasses import dataclass
from pathlib import Path

from anchors import BarcodeDetector


_WIDTH = 104
_SHORTS = POINTER(c_int16)
_native = CDLL(str(Path(__file__).with_name("tag_alignment.so")))
_native.align_tags.argtypes = [
    c_char_p, c_char_p, c_char_p, c_int, _SHORTS, _SHORTS, _SHORTS, c_char_p,
]
_native.score_umis.argtypes = [
    c_char_p, c_char_p, _SHORTS, _SHORTS, c_char_p, c_int, c_int, c_int, _SHORTS,
]
_native.align_tags.restype = _native.score_umis.restype = None


@dataclass
class TagAlignment:
    tag: str
    score: int
    call: bytes
    start: int
    end: int
    profile: object


@dataclass
class Evidence:
    sequence: bytes
    quality: bytes
    tail: object
    tags: list

    def score(self, alignment, umis):
        """Score lexically sorted UMI hypotheses against the original bases."""
        if not umis:
            return ()
        result = (c_int16 * len(umis))()
        low = max(0, alignment.start - 9)
        high = min(_WIDTH - 1, alignment.end + 10)
        _native.score_umis(
            self.sequence, self.quality, alignment.profile, self.tail,
            b"".join(umis), len(umis), low, high, result,
        )
        return result


class Caller(BarcodeDetector):
    def __init__(self, barcode_list):
        super().__init__(barcode_list)
        self._whitelist = tuple(sorted(self.barcode_indexer.seq_list))
        self._templates = "".join(self._whitelist).encode()

    def _find_barcode_umi_fwd(self, read_id, seq, q, span, start, end, polyt, hits):
        count = len(self._whitelist)
        profiles = (c_int16 * (_WIDTH * count))()
        tail = (c_int16 * _WIDTH)()
        scores = (c_int16 * count)()
        calls = bytes(11 * count)
        sequence, quality = seq.encode(), bytes(q)
        # The smoke fixture uses a full read and can propose a low-complexity
        # opposite end on an anchor tie. The same alignment handles either input.
        _native.align_tags(sequence, quality, self._templates, count,
                           profiles, tail, scores, calls)
        order = sorted(range(count), key=lambda i: -scores[i])
        alignments = []
        for i in order[:16]:
            offset = 11 * i
            if scores[i] < scores[order[0]] - 132 or not calls[offset]:
                break
            profile = (c_int16 * _WIDTH).from_buffer_copy(profiles, i * _WIDTH * 2)
            alignments.append(TagAlignment(
                self._whitelist[i], scores[i], calls[offset:offset + 9],
                calls[offset + 9], calls[offset + 10], profile,
            ))
        return Evidence(sequence, quality, tail, alignments)
EOF
# Mutable storage is required for native output.
sed -i 's/CDLL, POINTER, c_char_p/CDLL, POINTER, create_string_buffer, c_char_p/;s/        calls = bytes(11 \* count)/        buffer = create_string_buffer(11 * count)/;s/profiles, tail, scores, calls)/profiles, tail, scores, buffer)\n        calls = buffer.raw/' caller.py
sed -i '/^from array import array/d' caller.py
# step 13
python3 - <<'PY'
p='tag_alignment.c'
s=open(p).read().replace('#define P 52','#define P 53').replace('i<20','i<21').replace('i=20','i=21').replace('i<28','i<29').replace('i=28','i=29').replace('i<46','i<47').replace('i-28','i-29').replace('i=46','i=47').replace('i>=20','i>=21').replace('i<=28','i<=29').replace('i=21;i<=P','i=22;i<=P').replace('f[20]','f[21]').replace('i<=46','i<=47').replace('i-21','i-22').replace('i-39','i-40').replace('memcpy(row[0],f[21],sizeof(row[0]));','memcpy(row[1],f[21],sizeof(row[0]));')
open(p,'w').write(s)
PY
cat > umi_filtering.py <<'EOF'
"""Joint reconstruction of molecule families within one mapped gene."""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from math import log

from families import UMIFilter


_BASES = b"ACGT"
_VALID = (b"ACGT",) * 7 + (b"ACG",) * 2


def _fourmers(seq):
    return {seq[i:i + 4] for i in range(len(seq) - 3)}


def _initial_umi(call):
    return call.upper().replace(b"N", b"A")


def _splice_conflict(a, b):
    # Each intron must be compatible with every observed exon of the other read.
    return any(
        left < end and start < right
        for (before, left), (right, after) in zip(a, a[1:])
        for start, end in b
    ) or any(
        left < end and start < right
        for (before, left), (right, after) in zip(b, b[1:])
        for start, end in a
    )


def _coordinate_score(read, reference, rarity):
    a, b = read.corrected_exons, reference.corrected_exons
    if _splice_conflict(a, b):
        return -48
    score = 0
    for axis, x, y in ((0, a[0][0], b[0][0]), (1, a[-1][1], b[-1][1])):
        delta = abs(x - y)
        if delta <= 8:
            score += rarity[axis][x] - delta * 0.65
        else:
            score -= 11
    return score


@dataclass
class Molecule:
    key: tuple
    members: dict = field(default_factory=dict)

    def coordinate_score(self, read, rarity):
        if len(self.members) <= 16:
            references = self.members.values()
        else:
            # Bound work on deep families. Members were inserted in confidence order.
            references = self.references
        best = max((_coordinate_score(read, other, rarity)
                    for other in references if other.read_id != read.read_id),
                   default=-25)
        return best

    def add(self, read):
        self.members[read.read_id] = read
        if len(self.members) in (16, 24, 48, 96) or (
            len(self.members) > 96 and len(self.members) % 128 == 0
        ):
            ordered = sorted(self.members.values(), key=lambda r: (r.span, r.read_id))
            self.references = ordered[::max(1, len(ordered) // 13)]
            self.references.append(ordered[-1])


class Gene:
    def __init__(self, reads):
        self.reads = reads
        self.families = {}
        self.index = defaultdict(set)
        self.endpoints = defaultdict(set)
        self.feature_cache = {}
        self.support = Counter()
        self.rarity = self._endpoint_rarity()
        for read in reads:
            tags = read.evidence.tags
            if len(tags) == 1 or tags[0].score - tags[1].score >= 28:
                self.support[tags[0].tag] += 1
        self.max_support = max(self.support.values(), default=0)

    def _endpoint_rarity(self):
        # Count distinct putative molecules to keep PCR jackpots from inflating
        # the estimated background frequency of a mapped endpoint.
        seen = set()
        hist = [[0] * 4097 for _ in range(2)]
        for read in self.reads:
            a = read.evidence.tags[0]
            x, y = read.corrected_exons[0][0], read.corrected_exons[-1][1]
            k = a.tag, _initial_umi(a.call), x // 12, y // 12
            if k in seen:
                continue
            seen.add(k)
            hist[0][x] += 1
            hist[1][y] += 1
        result = []
        for axis in hist:
            cumulative = [0]
            for count in axis:
                cumulative.append(cumulative[-1] + count)
            result.append([
                min(26, max(1, 7.0 * log((len(seen) + 22) /
                    (cumulative[min(4097, x + 9)] - cumulative[max(0, x - 8)] + 5))))
                for x in range(4097)
            ])
        return result

    def _tag_prior(self, tag):
        return max(-20, 5 * log((self.support[tag] + 4) / (self.max_support + 4)))

    @staticmethod
    def _endpoint_keys(read, tag):
        exons = read.corrected_exons
        return (tag, 0, exons[0][0] // 9), (tag, 1, exons[-1][1] // 9)

    def _create(self, key):
        family = self.families[key] = Molecule(key)
        tag, umi = key
        for mer in _fourmers(umi):
            self.index[tag, mer].add(umi)
        return family

    def _add(self, family, read):
        family.add(read)
        for key in self._endpoint_keys(read, family.key[0]):
            self.endpoints[key].add(family.key[1])

    def _features(self, read, a):
        key = read.read_id, a.tag
        if key not in self.feature_cache:
            umi = _initial_umi(a.call)
            raw = read.evidence.sequence[max(0, a.start - 1):a.end + 1]
            self.feature_cache[key] = umi, _fourmers(raw) | _fourmers(umi)
        return self.feature_cache[key]

    def _candidates(self, read, alignment, umi, mers):
        tag = alignment.tag
        hits = set().union(*(self.index.get((tag, mer), ()) for mer in mers))
        # Endpoint bins also rescue observations with multiple UMI indels.
        for spot, axis, coordinate in self._endpoint_keys(read, tag):
            for offset in (-1, 0, 1):
                nearby = self.endpoints.get((spot, axis, coordinate + offset), ())
                if len(nearby) <= 30:
                    hits.update(nearby)
        hits.add(umi)
        return sorted(hits)

    def choose(self, read):
        evidence = read.evidence
        best = None
        best_score = float("-inf")
        for a in evidence.tags:
            prior = self._tag_prior(a.tag)
            if a.score + prior + 103 < best_score:
                continue
            own, mers = self._features(read, a)
            # Starting a new family uses the unrestricted UMI likelihood. The
            # consensus step estimates the bases that were unobserved here.
            new_score = a.score + prior
            if new_score > best_score:
                best, best_score = (a.tag, own), new_score
            candidates = self._candidates(read, a, own, mers)
            for umi, likelihood in zip(candidates, evidence.score(a, candidates)):
                key = a.tag, umi
                family = self.families.get(key)
                if family is None:
                    continue
                n = len(family.members) - (read.read_id in family.members)
                if n == 0 or likelihood + prior + 103 < best_score:
                    continue
                mapped = family.coordinate_score(read, self.rarity)
                score = likelihood + prior + 30 + mapped + min(21, 6 * log(n + 0.25))
                if score > best_score:
                    best, best_score = key, score
        return best

    def _read_rank(self, read):
        a = read.evidence.tags[0]
        margin = min(55, a.score - read.evidence.tags[1].score) if len(read.evidence.tags) > 1 else 55
        uncertain = sum(base >= 97 for base in a.call)
        raw_q = read.evidence.quality[a.start:a.end]
        return (uncertain * 25 + abs(len(raw_q) - 9) * 15
                + sum(q < 17 for q in raw_q) * 3 - margin * 0.38,
                -a.score, read.read_id)

    @staticmethod
    def _variants(umi):
        variants = {umi}
        for i, bases in enumerate(_VALID):
            variants.update(umi[:i] + bytes((base,)) + umi[i + 1:] for base in bases)
        return variants

    def _consensus(self, family):
        tag, umi = family.key
        if not family.members:
            return umi
        observations = []
        for read in family.members.values():
            a = next((a for a in read.evidence.tags if a.tag == tag), None)
            if a is not None:
                observations.append((read.evidence, a))
        if not observations:
            return umi
        # Most families already have a perfectly supported common UMI.
        if all(a.call == umi and a.end - a.start == 9 for _, a in observations):
            return umi
        for _ in range(2):
            variants = self._variants(umi)
            for _, a in observations:
                variants.add(_initial_umi(a.call))
                if a.call.count(b"n") or a.end - a.start != 9:
                    shortened = a.call.upper().replace(b"N", b"")
                    if len(shortened) == 8:
                        for i, bases in enumerate(_VALID):
                            variants.update(shortened[:i] + bytes((base,)) + shortened[i:]
                                            for base in bases)
            variants.add(umi)
            ordered = sorted(u for u in variants if u[-1] != 84 and u[-2] != 84)
            scores = [0] * len(ordered)
            for evidence, a in observations:
                for i, score in enumerate(evidence.score(a, ordered)):
                    scores[i] += score - a.score
            best = max(range(len(ordered)), key=lambda i: (scores[i], ordered[i] == umi))
            revised = ordered[best]
            if revised == umi:
                break
            umi = revised
        return umi

    def _refine(self):
        new_families = {}
        for family in self.families.values():
            if not family.members:
                continue
            key = family.key[0], self._consensus(family)
            new_families.setdefault(key, []).extend(family.members.values())
        self.families.clear()
        self.index.clear()
        self.endpoints.clear()
        for key, reads in new_families.items():
            family = self._create(key)
            for read in reads:
                self._add(family, read)

    def reconstruct(self):
        ordered = sorted(self.reads, key=self._read_rank)
        for read in ordered:
            key = self.choose(read)
            family = self.families.get(key) or self._create(key)
            self._add(family, read)
        self._refine()
        primary = {read_id: family for family in self.families.values()
                   for read_id in family.members}
        # Revisit weak observations after all loci and corrected UMIs are available.
        for read in reversed(ordered):
            family = primary[read.read_id]
            key = self.choose(read)
            if key == family.key:
                continue
            target = self.families.get(key)
            if target is None or not target.members:
                continue
            del family.members[read.read_id]
            self._add(target, read)
        self._refine()
        return {
            (tag, umi.decode()): sorted(family.members.values(), key=lambda r: r.read_id)
            for (tag, umi), family in self.families.items() if family.members
        }


class Filter(UMIFilter):
    def _construct_umi_dict(self, molecule_list):
        return Gene(molecule_list).reconstruct()
EOF
# step 19
sed -i 's/+ 30 + mapped + min(21, 6 \* log(n + 0.25))/+ 63 + mapped + min(32, 9 * log(n + 0.25))/;s/+ 103/+ 153/g' umi_filtering.py
# step 27
sed -i 's/+ 63 + mapped/+ 87 + mapped/;s/+ 153/+ 175/g' umi_filtering.py
# step 29
python3 - <<'PY'
p='tag_alignment.c';s=open(p).read().replace('#define W 104','#define W 120').replace('#define T 22','#define T 30')
s=s.replace('    memset(row[0],0,sizeof(row[0]));\n    for (int i=1;i<=T;i++)', '''    int terminal=119;
    while (terminal>0 && q[terminal]==15) terminal--;
    terminal++;
    for (int j=0; j<W; j++)
        row[0][j] = (terminal>40 && terminal<110)
            ? (j<terminal ? -75*(terminal-j) : -21*(j-terminal)) : 0;
    for (int i=1;i<=T;i++)''');open(p,'w').write(s)
p='caller.py';s=open(p).read().replace('_WIDTH = 104','_WIDTH = 120')
s=s.replace('        # The smoke fixture uses a full read and can propose a low-complexity\n        # opposite end on an anchor tie. The same alignment handles either input.\n','')
open(p,'w').write(s)
PY
# step 36
python3 - <<'PY'
p='umi_filtering.py';s=open(p).read()
s=s.replace('_BASES = b"ACGT"\n','')
s=s.replace('    score = 0\n    for axis', '    score = 0\n    close = 0\n    for axis')
s=s.replace('            score += rarity[axis][x] - delta * 0.65','            close += 1\n            score += rarity[axis][x] - delta * 0.75')
s=s.replace('    return score\n\n\n@dataclass','    return score + (10 if close == 2 else 0)\n\n\n@dataclass')
s=s.replace('if len(nearby) <= 30:', 'if len(nearby) <= 65:')
s=s.replace('        hits.add(umi)\n        return sorted(hits)', '''        if len(hits) > 140:
            hits = set(sorted(hits, key=lambda u: (-len(_fourmers(u) & mers), u))[:140])
        hits.add(umi)
        return sorted(hits)''')
s=s.replace('        for _ in range(2):','        for step in range(3):')
s=s.replace('            variants.add(umi)\n            ordered', '''            if step == 0 and len(observations) > 1:
                calls = {_initial_umi(a.call) for _, a in observations}
                if len(calls) > 1:
                    for i in range(9):
                        shortened = umi[:i] + umi[i + 1:]
                        for j, bases in enumerate(_VALID):
                            variants.update(shortened[:j] + bytes((base,)) + shortened[j:]
                                            for base in bases)
            variants.add(umi)
            ordered''')
s=s.replace(' + 87 + mapped + min(32, 9 * log(n + 0.25))',' + 78 + mapped + min(34, 10 * log(n + 0.25))')
open(p,'w').write(s)
PY
# step 38
python3 - <<'PY'
p='tag_alignment.c';s=open(p).read().replace('#include <stdint.h>','#include <stdint.h>\n#include <math.h>')
s=s.replace('    int base[W];','    int base[W];\n    int deletion;\n    int terminal;')
s=s.replace('    for (int j=0; j<W-1; j++) {','''    int terminal=119, low=0;
    while (terminal>0 && q[terminal]==15) terminal--;
    o->terminal=terminal+1;
    for (int j=0; j<=terminal; ++j) low += q[j]<9;
    double rate=(low+1.8)/(0.29*(terminal+1)+23.0);
    if (rate>0.24) rate=0.24;
    int sub=(int)round(8*log(rate*0.77));
    int ins=(int)round(8*log(rate*0.35));
    o->deletion=(int)round(8*log(rate*0.32));
    for (int j=0; j<W-1; j++) {''',1)
s=s.replace('q[j] < 9 ? -18 : q[j] <= 16 ? -28 : -80','q[j] < 9 ? sub+7 : q[j] <= 16 ? sub : -94').replace('q[j] < 9 ? -20 : q[j] <= 15 ? -30 : -83','q[j] < 9 ? ins+7 : q[j] <= 15 ? ins : -96')
s=s.replace('prev[0]-28','prev[0]+o->deletion').replace('prev[j]-28','prev[j]+o->deletion').replace('prev[W-1]-28','prev[W-1]+o->deletion').replace('dp[i-1][j]-28','dp[i-1][j]+o->deletion')
s=s.replace("            if (o->match[j-1]<0) out[i-1] += 'a'-'A';",'''            if (o->match[j-1]<0) {
                out[i-1] = o->base[j-1]==0 ? 'c' : 'a';
            }''')
s=s.replace('    int terminal=119;\n    while (terminal>0 && q[terminal]==15) terminal--;\n    terminal++;','    int terminal=o.terminal;')
open(p,'w').write(s)
PY
# step 41
python3 - <<'PY'
p='umi_filtering.py';s=open(p).read()
s=s.replace('        self.endpoints = defaultdict(set)\n', '        self.endpoints = defaultdict(set)\n        self.locations = defaultdict(set)\n')
s=s.replace('        self.support = Counter()\n', '        self.support = Counter()\n        distinct = defaultdict(set)\n')
s=s.replace('                self.support[tags[0].tag] += 1\n','''                self.support[tags[0].tag] += 1
                distinct[tags[0].tag].add(_initial_umi(tags[0].call))
        self.density_penalty = {
            tag: max(0, min(24, 6 * log(len(keys) / 25)))
            for tag, keys in distinct.items()
        }
''')
s=s.replace('        for key in self._endpoint_keys(read, family.key[0]):\n            self.endpoints[key].add(family.key[1])','''        for key in self._endpoint_keys(read, family.key[0]):
            self.endpoints[key].add(family.key[1])
            self.locations[key[1:]].add(family.key)''')
s=s.replace('            prior = self._tag_prior(a.tag)\n','            prior = self._tag_prior(a.tag)\n            density = self.density_penalty.get(a.tag, 0)\n')
s=s.replace(' + 78 + mapped + min(34, 10 * log(n + 0.25))',' + 86 - density + mapped + min(34, 10 * log(n + 0.25))')
s=s.replace('        self.endpoints.clear()\n','        self.endpoints.clear()\n        self.locations.clear()\n')
s=s.replace('    def reconstruct(self):\n        ordered = sorted(self.reads, key=self._read_rank)','''    def _location_only(self, read):
        # The proposed orientation can be an insert-only window. A flat
        # placeholder quality profile identifies those windows in this model.
        first, last = self._endpoint_keys(read, None)
        nearby = []
        for _, axis, bin_index in (first, last):
            nearby.append(set().union(*(self.locations.get((axis, bin_index + offset), ())
                                        for offset in (-1, 0, 1))))
        both = nearby[0] & nearby[1]
        if len(both) > 120:
            return None
        candidates = []
        for key in sorted(both):
            family = self.families[key]
            if not family.members:
                continue
            geometry = family.coordinate_score(read, self.rarity)
            if geometry >= 13:
                candidates.append((geometry + min(19, 6 * log(len(family.members))), key))
        return max(candidates)[1] if candidates else None

    def reconstruct(self):
        blind = [r for r in self.reads if r.evidence.quality.count(15) == 120]
        ordered = sorted((r for r in self.reads if r.evidence.quality.count(15) != 120),
                         key=self._read_rank)''')
s=s.replace('        self._refine()\n        return {','''        self._refine()
        # Attach these after consensus so an insert-only window cannot distort
        # a UMI or become evidence for another read.
        pending = [(read, self._location_only(read)) for read in blind]
        for read, key in pending:
            if key is None:
                a = read.evidence.tags[0]
                key = a.tag, _initial_umi(a.call)
            family = self.families.get(key) or self._create(key)
            self._add(family, read)
        return {''')
open(p,'w').write(s)
PY
# step 45
python3 - <<'PY'
p='umi_filtering.py';s=open(p).read()
s=s.replace('from families import UMIFilter','from anchors import BarcodeDetector\nfrom families import UMIFilter')
s=s.replace('_VALID =', '_LINKER = BarcodeDetector.LINKER.encode()\n_VALID =')
s=s.replace('        distinct = defaultdict(set)\n','        distinct = defaultdict(set)\n        self.exact_support = Counter()\n')
s=s.replace('                distinct[tags[0].tag].add(_initial_umi(tags[0].call))','''                a = tags[0]
                distinct[a.tag].add(_initial_umi(a.call))
                if a.call.isupper() and a.end - a.start == 9:
                    self.exact_support[a.tag, a.call] += 1''')
s=s.replace('        best_score = float("-inf")\n        for a in evidence.tags:', '''        best_score = float("-inf")
        preferred = evidence.tags[0]
        linker = evidence.sequence.find(_LINKER)
        for a in evidence.tags:''')
s=s.replace('            prior = self._tag_prior(a.tag)\n            density', '''            prior = self._tag_prior(a.tag)
            if a is not preferred and linker >= 0:
                observed_left = min(8, linker)
                positions = (*range(linker - observed_left, linker),
                             *range(linker + len(_LINKER), linker + len(_LINKER) + 6))
                top = preferred.tag[8 - observed_left:]
                if all(evidence.sequence[j] == ord(base) for j, base in zip(positions, top)):
                    alternate = a.tag[8 - observed_left:]
                    prior -= 31 * sum(
                        evidence.quality[j] >= 17 and x != y
                        for j, x, y in zip(positions, top, alternate)
                    )
            density''')
s=s.replace('                score = likelihood + prior + 86 - density + mapped + min(34, 10 * log(n + 0.25))\n', '''                score = likelihood + prior + 86 - density + mapped + min(34, 10 * log(n + 0.25))
                if umi != own and a.call == own and a.end - a.start == 9:
                    differences = [i for i in range(9) if umi[i] != own[i]]
                    if len(differences) == 1:
                        i = differences[0]
                        if evidence.quality[a.start + i] >= 17:
                            score -= 59 if 0 < i < 8 else 44
                        if self.exact_support[a.tag, own] >= 2:
                            score -= 32
''')
open(p,'w').write(s)
PY
# step 49
sed -i 's/ + 86 - density/ + 100 - density/;s/if self.exact_support\[a.tag, own\] >= 2:/if self.exact_support[a.tag, own] >= 2 and self.exact_support[a.tag, umi] >= 2:\n                            continue\n                        if self.exact_support[a.tag, own] >= 2:/' umi_filtering.py
# step 53
python3 - <<'PY'
p='umi_filtering.py';s=open(p).read()
s=s.replace('if other.read_id != read.read_id),','if other.read_id != read.read_id and other.read_id in self.members),')
s=s.replace('        linker = evidence.sequence.find(_LINKER)\n','        linker = evidence.sequence.find(_LINKER, 0, len(evidence.sequence) - 6)\n')
s=s.replace('        for read in reversed(ordered):\n            family = primary[read.read_id]\n            key = self.choose(read)\n            if key == family.key:\n                continue\n            target = self.families.get(key)\n            if target is None or not target.members:\n                continue\n            del family.members[read.read_id]\n            self._add(target, read)\n        self._refine()', '''        for read in reversed(ordered):
            family = primary[read.read_id]
            key = self.choose(read)
            if key == family.key:
                continue
            target = self.families.get(key)
            if target is None or not target.members:
                continue
            del family.members[read.read_id]
            self._add(target, read)
        self._refine()''')
open(p,'w').write(s)
p='caller.py';s=open(p).read().replace('order[:16]','order[:24]').replace(' - 132',' - 156');open(p,'w').write(s)
p='tag_alignment.c';s=open(p).read().replace('global-145','global-165')
s=s.replace('#define P 53','#define PRIMER_LENGTH 21\n#define LEFT_END (PRIMER_LENGTH + 8)\n#define LINKER_END (LEFT_END + 18)\n#define P (LINKER_END + 6)')
s=s.replace('    int terminal=119, low=0;','''    /* The insert uses fixed quality 15. Estimate the error rate from the
       frequency of scores below nine in the tag-bearing prefix. */
    int terminal=119, low=0;''')
s=s.replace('    int terminal=o.terminal;', '''    /* Use the quality transition at the insert to constrain the tail end.
       The soft right edge allows terminal tag bases with quality 15. */
    int terminal=o.terminal;''')
s=s.replace('i<21','i<PRIMER_LENGTH').replace('i=21;i<29','i=PRIMER_LENGTH;i<LEFT_END').replace('i=29;i<47','i=LEFT_END;i<LINKER_END').replace('i-29','i-LEFT_END').replace('i=47','i=LINKER_END').replace('i>=21','i>=PRIMER_LENGTH').replace('i<=29','i<=LEFT_END').replace('i=22','i=PRIMER_LENGTH+1').replace('f[21]','f[PRIMER_LENGTH]').replace('i-22','i-PRIMER_LENGTH-1').replace('i<=47','i<=LINKER_END').replace('i-40','i-LINKER_END+7')
s=s.replace('    int lo[P+1],hi[P+1];','''    /* Bound the whitelist alignments using a relaxed template with
       unrestricted tag bases. Keep a band of near-optimal paths. */
    int lo[P+1],hi[P+1];''')
s=s.replace('    const char *previous=NULL;','''    /* Sorted hypotheses reuse the dynamic programming rows for shared
       UMI prefixes. */
    const char *previous=NULL;''')
open(p,'w').write(s)
PY
# step 59
python3 - <<'PY'
p='umi_filtering.py';s=open(p).read()
s=s.replace('from math import log','from heapq import nsmallest\nfrom math import log')
s=s.replace('        self.feature_cache = {}','        self.feature_cache = {}\n        self.seed_mers = {}')
s=s.replace('        for mer in _fourmers(umi):','        if umi not in self.seed_mers:\n            self.seed_mers[umi] = _fourmers(umi)\n        for mer in self.seed_mers[umi]:')
s=s.replace('        for spot, axis, coordinate in self._endpoint_keys(read, tag):','        endpoint_hits = Counter()\n        for spot, axis, coordinate in self._endpoint_keys(read, tag):')
s=s.replace('                    hits.update(nearby)\n        if len(hits) > 140:\n            hits = set(sorted(hits, key=lambda u: (-len(_fourmers(u) & mers), u))[:140])','''                    endpoint_hits.update(nearby)
        hits.update(endpoint_hits)
        if len(hits) > 140:
            hits = set(nsmallest(
                140, hits, key=lambda u: (-len(self.seed_mers[u] & mers)
                                         - 2 * endpoint_hits[u], u),
            ))''')
open(p,'w').write(s)
PY
# step 63
python3 - <<'PY'
p='caller.py';s=open(p).read().replace('    quality: bytes\n    tail:', '    quality: bytes\n    tag_extent: int\n    tail:')
s=s.replace('        return Evidence(sequence, quality, tail, alignments)','        return Evidence(sequence, quality, len(quality.rstrip(b"\\x0f")), tail, alignments)')
open(p,'w').write(s)
p='umi_filtering.py';s=open(p).read()
s=s.replace('max(0, min(24, 6 * log(len(keys) / 25)))','max(0, min(77, 15 * log(len(keys) / 24)))')
s=s.replace('    def _features(self, read, a):','''    @staticmethod
    def _clean(evidence, a):
        return (evidence.tag_extent >= 60 and a.end - a.start == 9
                and a.call.isupper() and a.score >= 10 * evidence.tag_extent - 15)

    def _features(self, read, a):''')
s=s.replace('        linker = evidence.sequence.find(_LINKER, 0, len(evidence.sequence) - 6)','''        linker = evidence.sequence.find(_LINKER, 0, len(evidence.sequence) - 6)
        clean = self._clean(evidence, preferred)''')
s=s.replace('            prior = self._tag_prior(a.tag)\n', '''            if clean and a.score < preferred.score - 20:
                continue
            prior = self._tag_prior(a.tag)
''')
s=s.replace('            candidates = self._candidates(read, a, own, mers)','            candidates = [own] if clean else self._candidates(read, a, own, mers)')
s=s.replace('        if not observations:\n            return umi','''        if not observations:
            return umi
        pristine = Counter(a.call for evidence, a in observations if self._clean(evidence, a))
        if pristine:
            return pristine.most_common(1)[0][0]''')
open(p,'w').write(s)
PY
# step 67
sed -i 's/min(77, 15 \* log/min(64, 12 * log/' umi_filtering.py
# step 72
sed -i 's/min(64, 12 \* log/min(71, 14 * log/' umi_filtering.py
