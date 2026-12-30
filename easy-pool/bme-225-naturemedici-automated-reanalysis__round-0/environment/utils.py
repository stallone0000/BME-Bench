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
def estimate(case, pairs):
    raise NotImplementedError
