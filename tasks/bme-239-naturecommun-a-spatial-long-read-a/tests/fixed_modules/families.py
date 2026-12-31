
############################################################################
# Copyright (c) 2022-2026 University of Helsinki
# All Rights Reserved
# See file LICENSE for details.
############################################################################
# Modified 2026-12-30. Unique mappings only. Emit membership with each representative.
from collections import defaultdict
from dataclasses import dataclass

@dataclass(frozen=True)
class ReadAssignment:
    read_id: int
    span: int
    corrected_exons: tuple
    evidence: object

class UMIFilter:
    def __init__(self):
        self.duplicated_molecule_counts = defaultdict(int)

    def _process_duplicates(self, molecule_list):
        resulting_reads = []
        umi_dict = self._construct_umi_dict(molecule_list)
        if not isinstance(umi_dict, dict):
            raise TypeError("a dictionary of families is required")
        original = {m.read_id: m for m in molecule_list}
        for umi in umi_dict.keys():
            items = umi_dict[umi]
            if not isinstance(umi, tuple) or len(umi) != 2:
                raise ValueError("expected a (tag, UMI) pair")
            if not isinstance(items, list) or not items or any(original.get(m.read_id) is not m for m in items):
                raise ValueError("invalid family membership")
            if any(x.read_id >= y.read_id for x,y in zip(items,items[1:])):
                raise ValueError("unordered family")
            duplicate_count = len(umi_dict[umi])
            self.duplicated_molecule_counts[duplicate_count] += 1
            # Select best read from duplicates
            best_read = umi_dict[umi][0]
            for m in umi_dict[umi]:
                # Prefer more exons
                if len(m.corrected_exons) > len(best_read.corrected_exons):
                    best_read = m
                # Prefer longer transcripts
                elif (len(m.corrected_exons) == len(best_read.corrected_exons) and
                      m.corrected_exons[-1][1] - m.corrected_exons[0][0] >
                      best_read.corrected_exons[-1][1] - best_read.corrected_exons[0][0]):
                    best_read = m
            resulting_reads.append((best_read.read_id, umi, [m.read_id for m in umi_dict[umi]]))
        return resulting_reads
