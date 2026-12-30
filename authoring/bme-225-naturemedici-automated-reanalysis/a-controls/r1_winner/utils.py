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
from ctypes import CDLL, POINTER, Structure, c_double, c_int
from functools import lru_cache
from math import log, log1p
from pathlib import Path


class _Site(Structure):
    _fields_ = [('fixed', c_int), ('phase_anchor', c_int), ('phase_side', c_int), ('dn', c_double),
                ('reference_log', c_double * 3), ('carrier_log', c_double * 3)]


class _Call(Structure):
    _fields_ = [('index', c_int), ('bit', c_int), ('flip', c_double), ('change', c_double)]


class _Interval(Structure):
    _fields_ = [('sample', c_int), ('offset', c_int), ('count', c_int), ('junk', c_double)]


@lru_cache(maxsize=1)
def _posterior_function():
    folder = Path(__file__).resolve().parent
    try:
        library = CDLL(str(folder / '_family_posterior.so'))
    except OSError:
        # Source-only checkouts can build the same backend on their local CPU.
        from subprocess import run
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory:
            binary = str(Path(directory) / '_family_posterior.so')
            run(['g++', '-std=c++17', '-O3', '-DNDEBUG', '-shared', '-fPIC',
                 str(folder / 'family_posterior.cpp'), '-o', binary], check=True)
            library = CDLL(binary)
    function = library.family_posterior
    function.argtypes = [c_int, POINTER(_Site), c_int, POINTER(_Interval), POINTER(_Call),
                         c_int, POINTER(c_int), c_int, POINTER(c_double), POINTER(c_double)]
    function.restype = None
    return function


def _read_log_likelihoods(reads, rate):
    alt, ref = log(rate), log1p(-rate)
    return (c_double * 3)(*(count * alt + (depth - count) * ref for depth, count in reads))


def estimate(case, pairs):
    sites = case['sites']
    fixed = [{'M': 0, 'F': 1, '': -1}[site['confirmed']] for site in sites]
    phase_members = defaultdict(list)
    phase_orientation = {}
    for i, site in enumerate(sites):
        if site['phase'] is not None:
            group, side = site['phase']
            phase_members[group].append((i, side))
            if fixed[i] >= 0:
                phase_orientation[group] = fixed[i] ^ side

    intervals, calls = [], []

    def add_interval(sample, junk, records):
        intervals.append(_Interval(sample, len(calls), len(records), junk))
        calls.extend(_Call(*record) for record in records)

    for group, members in phase_members.items():
        if group in phase_orientation:
            for i, side in members:
                fixed[i] = phase_orientation[group] ^ side
        elif len(members) > 1:
            add_interval(-1, 0, [(i, side, 0, 0) for i, side in members])

    for junk, records in case.get('fragments', ()):
        add_interval(0, junk, [(i, bit, flip, 0) for i, bit, flip in records])
    for sample, junk, records in case.get('molecules', ()):
        add_interval('PMFS'.index(sample), junk, records)

    inputs = (_Site * len(sites))()
    for i, site in enumerate(sites):
        phase = site['phase']
        anchor, side = (phase_members[phase[0]][0][0], phase[1]) if phase else (-1, 0)
        inputs[i] = _Site(fixed[i], anchor, side, 0 if site['confirmed'] else site['dn'],
                          _read_log_likelihoods(site['reads'], site['error']),
                          _read_log_likelihoods(site['reads'], site['bias']))
    pair_indices = (c_int * (2 * len(pairs)))(*(i for pair in pairs for i in pair))
    origin = (c_double * len(sites))()
    scores = (c_double * (2 * len(pairs)))()
    _posterior_function()(len(sites), inputs, len(intervals), (_Interval * len(intervals))(*intervals),
                          (_Call * len(calls))(*calls), len(pairs), pair_indices,
                          case['affected'], origin, scores)
    return list(origin), [scores[i:i + 2] for i in range(0, len(scores), 2)]
