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
import ctypes
from functools import cache
import math
from pathlib import Path
import subprocess
import tempfile


class _Fragment(ctypes.Structure):
    _fields_ = [
        ('count', ctypes.c_int),
        ('site', ctypes.c_int * 7),
        ('observed', ctypes.c_int),
        ('junk', ctypes.c_double),
        ('flip', ctypes.c_double * 7),
    ]


@cache
def _family_solver():
    source = Path(__file__).with_name('phase_inference.cpp')
    with tempfile.TemporaryDirectory(prefix='family-inference-') as directory:
        library = Path(directory) / 'phase_inference.so'
        subprocess.run(['c++', '-std=c++17', '-O3', '-fPIC', '-shared',
                        str(source), '-o', str(library)], check=True, stdout=subprocess.DEVNULL)
        infer = ctypes.CDLL(str(library)).infer_family
    integer_array = ctypes.POINTER(ctypes.c_int)
    double_array = ctypes.POINTER(ctypes.c_double)
    infer.argtypes = [ctypes.c_int, integer_array, ctypes.POINTER(_Fragment), ctypes.c_int,
                      double_array, double_array, integer_array, ctypes.c_int,
                      double_array, double_array]
    infer.restype = None
    return infer


def _read_evidence(depth, alt, bias, error):
    if depth == 0 or bias == error:
        return 0.0, 0.0
    # Remove the common scale from the two binomial likelihoods.
    ratio = (alt * (math.log(bias) - math.log(error))
             + (depth - alt) * (math.log1p(-bias) - math.log1p(-error)))
    return min(0.0, -ratio), min(0.0, ratio)


def _site_evidence(site):
    mother, father, sibling = [_read_evidence(*reads, site['bias'], site['error'])
                               for reads in site['reads']]
    dn = site['dn'] if not site['confirmed'] else 0.0
    log_inherited = math.log1p(-dn)
    new = math.log(dn) + mother[0] + father[0] + sibling[0] if dn else -math.inf
    parents = [log_inherited + mother[1] + father[0],
               log_inherited + mother[0] + father[1]]
    shared_carrier = [0.0, 0.0]
    unary = []
    for sharing in range(4):
        for origin, parent in enumerate(('M', 'F')):
            if site['confirmed'] and site['confirmed'] != parent:
                unary.append(-math.inf)
                continue
            shared = (sharing >> origin) & 1
            inherited = parents[origin] + sibling[shared]
            high = max(inherited, new)
            low = min(inherited, new)
            ratio = math.exp(low - high)
            unary.append(high + math.log1p(ratio))
            if sharing == 3:
                shared_carrier[origin] = (1.0 if inherited >= new else ratio) / (1.0 + ratio)
    # The scale is common to all origins and sharing states at this site.
    scale = max(unary)
    return [value - scale for value in unary], shared_carrier


def estimate(case, pairs):
    sites = case['sites']
    size = len(sites)
    phase = (ctypes.c_int * size)(*([-1] * size))
    unary = (ctypes.c_double * (8 * size))()
    carrier = (ctypes.c_double * (2 * size))()
    phase_first = {}
    for i, site in enumerate(sites):
        if site['phase'] is not None:
            group, side = site['phase']
            first, first_side = phase_first.setdefault(group, (i, side))
            if first != i:
                phase[i] = 2 * first + (first_side ^ side)
        evidence, shared_carrier = _site_evidence(site)
        for mode in range(4):
            offset = 2 * (mode * size + i)
            unary[offset:offset + 2] = evidence[2 * mode:2 * mode + 2]
        carrier[2 * i:2 * i + 2] = shared_carrier

    fragments = (_Fragment * len(case['fragments']))()
    for fragment, (junk, calls) in zip(fragments, case['fragments'], strict=True):
        fragment.count = len(calls)
        fragment.junk = junk
        for k, (site, bit, flip) in enumerate(calls):
            fragment.site[k] = site
            fragment.observed |= bit << k
            fragment.flip[k] = flip

    count = len(pairs)
    endpoints = (ctypes.c_int * (2 * count))(*(index for pair in pairs for index in pair))
    paternal = (ctypes.c_double * size)()
    joint = (ctypes.c_double * (2 * count))()
    _family_solver()(size, phase, fragments, len(fragments), unary, carrier,
                     endpoints, count, paternal, joint)

    origin = []
    for site, probability in zip(sites, paternal, strict=True):
        if site['confirmed']:
            probability = float(site['confirmed'] == 'F')
        origin.append(min(1.0, max(0.0, probability)))

    scores = []
    for k, (i, j) in enumerate(pairs):
        u, v = origin[i], origin[j]
        phase_i, phase_j = sites[i]['phase'], sites[j]['phase']
        if phase_i is not None and phase_j is not None and phase_i[0] == phase_j[0]:
            trans = float(phase_i[1] != phase_j[1])
        else:
            lower, upper = abs(u - v), min(u + v, 2.0 - u - v)
            trans = max(lower, min(upper, joint[2 * k]))
        both = joint[2 * k + 1]
        concordant = both if case['affected'] else trans - both
        scores.append([trans, min(trans, max(0.0, concordant))])
    return origin, scores
