"""Adapter for a preannotated family block."""
from types import SimpleNamespace as NS
import utils
import run_small_filtering as filters


def candidates(case):
    ped = NS(participants={'P': NS(mother_id='M', father_id='F', sex=2),
                           'M': NS(affected=1), 'F': NS(affected=1)})
    variants = []
    for i, site in enumerate(case['sites']):
        phase = site['phase']
        coord = NS(chrom=case['chrom'], pos=site['pos'], string_format=i)
        carriers = {'P'} | set(site['confirmed'])
        variants.append(NS(coordinates=coord, het_samples=carriers,
                           phased={'P': {phase[0]: phase[1]}} if phase else {}))
    # Overlapping parent calls also enter the upstream index.
    for parent in ('M', 'F'):
        ped.participants[parent].sex = 2 if parent == 'M' else 1
    index = utils.find_comp_hets(variants, ped).get('P', {})
    valid = utils.FamilyCheck(ped).comp_het_explains_disease_in_family
    return [(i, v.coordinates.string_format) for i in sorted(index) for v in index[i]
            if v.coordinates.string_format > i and valid('P', variants[i], v)]


def run(case):
    marks = [filters.annotate(case, r) for r in case['rounds']]
    events = filters.releases(case, marks, candidates(case))
    pairs = sorted({(i, j) for t, i, j in events})
    origin, scores, *extra = utils.estimate(case, pairs)
    request = getattr(filters, 'dispatch', None)
    orders = request(case, marks, events, pairs, scores, *extra) if request else []
    return [events, origin, scores, orders, *extra]


if __name__ == '__main__':
    import json
    import sys
    for line in sys.stdin:
        json.dump([run(c) for c in json.loads(line)], sys.stdout, allow_nan=False)
        print(flush=True)
