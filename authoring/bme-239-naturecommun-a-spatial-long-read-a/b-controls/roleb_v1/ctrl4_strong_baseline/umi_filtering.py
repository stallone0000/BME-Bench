# Control 4: Strong competent classical filter
# Uses short_reads catalog, cross-batch family memory, directional 1-bp UMI collapsing,
# and within-family exon/3'-end consistency recombinant filtering.
# Deliberately does NOT model gene-level fragment_starts distance mu_g.
from collections import defaultdict
from families import UMIFilter


def _hamming(a, b):
    return sum(1 for x, y in zip(a, b) if x != y)


def _exons_compatible(e1, e2, tol3=12):
    """Check if two exon block tuples are compatible (allowing 5' shortening & +/-4 outer jitter)."""
    if abs(e1[-1][1] - e2[-1][1]) > tol3:
        return False
    # Terminal exon start must match exactly (surviving splice junction)
    if e1[-1][0] != e2[-1][0]:
        return False
    # Compare surviving internal junctions from 3' end backwards
    k = min(len(e1), len(e2))
    if k >= 2:
        # Upstream exon end of last intron must match
        if e1[-2][1] != e2[-2][1]:
            return False
    if k == 3:
        if e1[0][1] != e2[0][1] or e1[1][0] != e2[1][0]:
            return False
    return True


class Filter(UMIFilter):
    def __init__(self):
        super().__init__()
        # gene -> dict of (tag, umi) -> list of exon tuples committed in previous batches
        self.committed = defaultdict(lambda: defaultdict(list))
        # gene -> tag -> count
        self.sr_tag_counts = {}
        self.sr_by_tag = {}
        self.sr_exact = {}

    def _init_gene_sr(self, gene, short_reads):
        if gene in self.sr_exact:
            return
        exact = {}
        by_tag = defaultdict(list)
        tag_cnt = defaultdict(int)
        for tag, umi, cnt in short_reads:
            exact[(tag, umi)] = cnt
            by_tag[tag].append((umi, cnt))
            tag_cnt[tag] += cnt
        self.sr_exact[gene] = exact
        self.sr_by_tag[gene] = by_tag
        self.sr_tag_counts[gene] = tag_cnt

    def _construct_umi_dict(self, molecule_list):
        gene = self.gene
        self._init_gene_sr(gene, self.short_reads)
        sr_exact = self.sr_exact[gene]
        sr_by_tag = self.sr_by_tag[gene]
        sr_tag_cnt = self.sr_tag_counts[gene]
        prev = self.committed[gene]

        # Step 1: Resolve (tag, umi) for each read using top tag candidates + short_reads + committed families
        provisional = []
        for m in molecule_list:
            ev = m.evidence
            if ev is None:
                continue
            top_tags, umi, uq, ls = ev
            best_key = None
            best_score = -1e9
            top_sc = top_tags[0][1]

            for tag, tsc in top_tags:
                if top_sc - tsc > 6.0:
                    continue
                # Prior from short-read spatial abundance
                sc = tsc + 0.25 * (1.0 if sr_tag_cnt.get(tag, 0) > 0 else 0.0)
                # Exact match in committed or short_reads
                if (tag, umi) in prev:
                    if any(_exons_compatible(m.corrected_exons, pe) for pe in prev[(tag, umi)]):
                        sc += 5.0
                if (tag, umi) in sr_exact:
                    sc += 4.0 + min(2.0, 0.3 * sr_exact[(tag, umi)])
                    if sc > best_score:
                        best_score = sc
                        best_key = (tag, umi)
                else:
                    # Check 1-bp UMI neighbor in short_reads for this tag
                    best_u = umi
                    best_bonus = 0.0
                    for su, cnt in sr_by_tag.get(tag, ()):
                        if _hamming(umi, su) == 1:
                            # Quality-weighted bonus for snapping to SR UMI
                            diff_pos = [i for i in range(9) if umi[i] != su[i]][0]
                            q_pen = 0.0 if uq[diff_pos] <= 16 else 1.2
                            b = 3.0 + min(1.5, 0.2 * cnt) - q_pen
                            if b > best_bonus:
                                best_bonus = b
                                best_u = su
                    if sc + best_bonus > best_score:
                        best_score = sc + best_bonus
                        best_key = (tag, best_u)

            if best_key is not None:
                provisional.append((m, best_key, uq))

        # Step 2: Within-batch 1-bp UMI directional collapse for compatible inserts
        groups = defaultdict(list)
        for m, key, _uq in provisional:
            groups[key].append(m)

        # Sort keys by (committed_count + batch_count + sr_count) descending
        def key_strength(k):
            return (len(prev.get(k, ())) * 3 + len(groups[k]) * 2 + (2 if k in sr_exact else 0), k)

        ordered_keys = sorted(groups.keys(), key=key_strength, reverse=True)
        merged = {}
        key_remap = {}
        by_tag_active = defaultdict(list)
        for k in prev:
            by_tag_active[k[0]].append(k)

        for k in ordered_keys:
            tag, umi = k
            members = groups[k]
            # Try to merge singleton/low-support key into stronger 1-bp neighbor with compatible exons
            target = k
            if len(members) <= 2 and k not in sr_exact and k not in prev:
                for ak in by_tag_active[tag]:
                    if _hamming(umi, ak[1]) == 1:
                        ref_exons = prev.get(ak, []) + merged.get(ak, [])
                        if ref_exons and all(_exons_compatible(m.corrected_exons, re) for m in members for re in ref_exons[:3]):
                            target = ak
                            break
            if target == k:
                by_tag_active[tag].append(k)
            merged.setdefault(target, []).extend(m.corrected_exons for m in members)
            key_remap[k] = target

        final_groups = defaultdict(list)
        for k, members in groups.items():
            final_groups[key_remap[k]].extend(members)

        # Step 3: Within-family exon/3'-end consistency recombinant filtering
        result = {}
        for k, members in final_groups.items():
            members.sort(key=lambda m: m.read_id)
            prev_exons = prev.get(k, [])
            if prev_exons:
                # Filter out reads incompatible with previously committed family insert
                kept = [m for m in members if any(_exons_compatible(m.corrected_exons, pe) for pe in prev_exons)]
            elif len(members) >= 2:
                # Cluster by compatible exons; keep largest cluster (ties -> smallest read_id)
                clusters = []
                for m in members:
                    placed = False
                    for cl in clusters:
                        if _exons_compatible(m.corrected_exons, cl[0].corrected_exons):
                            cl.append(m)
                            placed = True
                            break
                    if not placed:
                        clusters.append([m])
                clusters.sort(key=lambda cl: (-len(cl), cl[0].read_id))
                kept = clusters[0]
            else:
                kept = members

            if kept:
                kept.sort(key=lambda m: m.read_id)
                result[k] = kept
                for m in kept:
                    prev[k].append(m.corrected_exons)

        return result
