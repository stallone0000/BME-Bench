"""Static consequence and release filters. See LICENSE."""
from typing import Any

BENIGN = 'benign'
PATHOGENIC = 'Pathogenic'

def is_pathogenic(significance: str) -> bool:
    return PATHOGENIC.lower() in significance.lower()

def first_value(value: Any) -> Any:
    return value[0] if isinstance(value, tuple | list) else value

def is_confident_benign(significance: str, stars: int) -> bool:
    return BENIGN in significance.lower() and stars > 0

def clinvar_category_flags(significance: str, stars: int, gene_ids: set[str], new_genes: set[str]) -> dict[str, int]:
    pathogenic = is_pathogenic(significance)
    return {
        'pathogenic_flag': int(pathogenic),
        'categorybooleanclinvarplp': int(pathogenic and stars > 0),
        'categorybooleanclinvar0star': int(pathogenic and stars == 0),
        'categorybooleanclinvar0starnewgene': int(pathogenic and stars == 0 and bool(gene_ids & new_genes)),
    }

def passes_population_rare(gnomad_af: float | None, pathogenic_flag: int, af_threshold: float) -> bool:
    return bool(pathogenic_flag) or (gnomad_af or 0.0) < af_threshold

def passes_ac_filter(
    info: Any,
    pathogenic_flag: int,
    af_threshold: float,
    min_ac_to_filter: int,
) -> bool:
    if pathogenic_flag:
        return True
    ac = first_value(info.get('AC')) or 0
    af = first_value(info.get('AF')) or 0.0
    return ac <= min_ac_to_filter or af < af_threshold

def consequences_for_gene(consequences: list[dict], gene_id: str) -> list[dict]:
    return [
        csq
        for csq in consequences
        if csq['gene_id'] == gene_id
        and (csq['biotype'] in ('protein_coding', 'snRNA') or 'NM' in csq.get('mane_id', ''))
    ]

def category_alphamissense(consequences: list[dict], am_threshold: float) -> int:
    return int(any((csq.get('am_pathogenicity') or 0.0) >= am_threshold for csq in consequences))

def category_high_impact(consequences: list[dict], critical_csqs: set[str]) -> int:
    return int(any(critical_csqs & set(csq['consequence'].split('&')) for csq in consequences))


def annotate(case, release):
    gene = case['gene']
    labels = []
    for site, (status, stars) in zip(case['sites'], release['ratings'], strict=True):
        csq = consequences_for_gene(site['csq'], gene)
        flags = clinvar_category_flags(status, stars, {gene}, set())
        override = flags['pathogenic_flag']
        if (is_confident_benign(status, stars)
                or not passes_population_rare(site['af'], override, 0.01)
                or not passes_ac_filter(site, override, 0.03, 4)):
            labels.append(0)
            continue
        high = category_high_impact(csq, {'stop_gained', 'frameshift', 'splice_donor', 'splice_acceptor'})
        support = category_alphamissense(csq, 0.85)
        labels.append(support | high << 1 | flags['categorybooleanclinvarplp'] << 2)
    return labels


# Extension point
def releases(case, marks, partners):
    history = {}
    events = []
    partners = sorted(partners)
    for t, (snapshot, masks) in enumerate(zip(case['rounds'], marks, strict=True)):
        if not snapshot['green']:
            continue
        stars = [rating[1] if mask & 4 else 0
                 for rating, mask in zip(snapshot['ratings'], masks, strict=True)]
        for i, j in partners:
            left, right = masks[i], masks[j]
            if not left or not right or not ((left | right) & 6):
                continue
            seen_left, seen_right, max_left, max_right = history.get((i, j), (0, 0, 0, 0))
            if left & ~seen_left or right & ~seen_right or stars[i] > max_left or stars[j] > max_right:
                events.append([t, i, j])
                history[i, j] = (seen_left | left, seen_right | right,
                                 max(max_left, stars[i]), max(max_right, stars[j]))
    return events
