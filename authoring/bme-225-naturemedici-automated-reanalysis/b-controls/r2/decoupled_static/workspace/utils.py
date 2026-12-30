"""Partner indexing and segregation. See LICENSE."""
from __future__ import annotations
from collections import defaultdict
from itertools import combinations_with_replacement

NO_COMP_HET_CHROMS = {'Y', 'M'}
X_CHROMOSOME = {'X'}

def find_comp_hets(var_list: list[VARIANT_MODELS], pedigree: PedigreeParser) -> CompHetDict:

    comp_het_results: CompHetDict = defaultdict(dict)

    for var_1, var_2 in combinations_with_replacement(var_list, 2):
        assert var_1.coordinates.chrom == var_2.coordinates.chrom

        if (var_1.coordinates == var_2.coordinates) or var_1.coordinates.chrom in NO_COMP_HET_CHROMS:
            continue

        for sample in var_1.het_samples.intersection(var_2.het_samples):
            phased = False

            if pedigree.participants[sample].sex == 1 and var_1.coordinates.chrom in X_CHROMOSOME:
                continue

            if sample in var_1.phased and sample in var_2.phased:
                for phase_set in [ps for ps in var_1.phased[sample] if ps in var_2.phased[sample]]:
                    if var_1.phased[sample][phase_set] == var_2.phased[sample][phase_set]:
                        phased = True
            if not phased:
                comp_het_results[sample].setdefault(var_1.coordinates.string_format, []).append(var_2)
                comp_het_results[sample].setdefault(var_2.coordinates.string_format, []).append(var_1)

    return comp_het_results

class FamilyCheck:
    def __init__(self, pedigree):
        self.pedigree = pedigree

    def comp_het_explains_disease_in_family(
        self,
        sample_id: str,
        variant_1: VARIANT_MODELS,
        variant_2: VARIANT_MODELS,
    ) -> bool:

        sample_ped_entry = self.pedigree.participants[sample_id]
        for parent in [sample_ped_entry.mother_id, sample_ped_entry.father_id]:
            if parent is None or self.pedigree.participants.get(parent, None) is None:
                continue

            if ((parent in variant_1.het_samples) and (parent in variant_2.het_samples)) or self.pedigree.participants[
                parent
            ].affected == 2:
                return False
        return True


# Extension point

import math as _m

_RACK_PERMS = ((0,1,2),(0,2,1),(1,0,2),(1,2,0),(2,0,1),(2,1,0))

def estimate(case, pairs):
    """Decoupled/static baseline: independent per-site reads + local rack QC,
    ignoring rack HMM transitions, fragments, molecules, and global sibling sharing."""
    sites = case['sites']
    n = len(sites)
    affected = bool(case['affected'])
    has_rack = ('rack' in sites[0]) and (sites[0]['rack'] is not None)
    origin = []
    for st in sites:
        conf = st['confirmed']
        if conf == 'M':
            origin.append(0.0); continue
        if conf == 'F':
            origin.append(1.0); continue
        dn = float(st['dn'])
        bias, err = float(st['bias']), float(st['error'])
        lb, l1b, le, l1e = _m.log(bias), _m.log(1.0 - bias), _m.log(err), _m.log(1.0 - err)
        dM, kM = st['reads'][0]; dF, kF = st['reads'][1]
        lws = []
        for z in (0, 1):
            w_z = []
            for d in (0, 1):
                if d == 1 and dn == 0.0: continue
                lp = _m.log(dn) if d == 1 else _m.log(1.0 - dn)
                cM = 1 if (z == 0 and d == 0) else 0
                cF = 1 if (z == 1 and d == 0) else 0
                if dM > 0: lp += (kM*lb + (dM-kM)*l1b) if cM else (kM*le + (dM-kM)*l1e)
                if dF > 0: lp += (kF*lb + (dF-kF)*l1b) if cF else (kF*le + (dF-kF)*l1e)
                if has_rack:
                    _, qc, ch = st['rack']
                    # Local QC only, ignoring sibling sharing and Markov reset
                    al = []
                    for a in range(6):
                        rl = _m.log(qc[a])
                        carr = (cM, cF, 0)
                        for m in range(3):
                            dm, km = ch[m]
                            if dm > 0:
                                rl += (km*lb + (dm-km)*l1b) if carr[_RACK_PERMS[a][m]] else (km*le + (dm-km)*l1e)
                        al.append(rl)
                    mx = max(al)
                    lp += mx + _m.log(sum(_m.exp(v - mx) for v in al))
                w_z.append(lp)
            mx = max(w_z)
            lws.append(mx + _m.log(sum(_m.exp(v - mx) for v in w_z)))
        mx = max(lws)
        e0, e1 = _m.exp(lws[0] - mx), _m.exp(lws[1] - mx)
        origin.append(e1 / (e0 + e1))

    scores = []
    for i, j in pairs:
        u, v = origin[i], origin[j]
        p = u * (1.0 - v) + (1.0 - u) * v
        q = (0.25 * p) if affected else (0.75 * p)
        scores.append([p, min(q, p)])

    if 'focus' in case and case['focus'] is not None:
        focus = case['focus']
        K = len(focus)
        law = []
        for h in range(1 << K):
            pr = 1.0
            for k, fi in enumerate(focus):
                u = origin[fi]
                pr *= u if ((h >> k) & 1) else (1.0 - u)
            law.append(pr)
        return origin, scores, law
    return origin, scores
