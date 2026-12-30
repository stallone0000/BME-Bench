"""Control 4 (strong-competent-baseline): short-read exact/1-edit lookup, spatial prior, cross-batch memory, directional UMI clustering."""
from collections import defaultdict
import math
from families import UMIFilter


def _hamming(a, b):
    return sum(1 for x, y in zip(a, b) if x != y)


class Filter(UMIFilter):
    def __init__(self):
        super().__init__()
        self.committed_by_gene = defaultdict(lambda: defaultdict(int))
        self.spot_counts_by_gene = defaultdict(lambda: defaultdict(float))

    def _construct_umi_dict(self, molecule_list):
        g = self.gene
        sr = self.short_reads

        sr_exact = {}
        sr_by_tag = defaultdict(list)
        sr_spot_tot = defaultdict(int)
        for tag, umi, cnt in sr:
            sr_exact[(tag, umi)] = cnt
            sr_by_tag[tag].append((umi, cnt))
            sr_spot_tot[tag] += cnt

        committed = self.committed_by_gene[g]
        spot_hist = self.spot_counts_by_gene[g]

        batch_spot = defaultdict(float)
        for m in molecule_list:
            ev = m.evidence
            if not ev or not ev.get("valid"):
                continue
            if ev["left_len"] >= 6 and ev["top_tags"]:
                t0, s0 = ev["top_tags"][0]
                s1 = ev["top_tags"][1][1] if len(ev["top_tags"]) > 1 else -1e9
                if s0 - s1 >= 2.0:
                    batch_spot[t0] += 1.0

        raw_groups = defaultdict(list)
        for m in molecule_list:
            ev = m.evidence
            if not ev or not ev.get("valid"):
                continue
            umi = ev["umi"]
            top_tags = ev["top_tags"]
            best_sc = top_tags[0][1]

            best_key = None
            best_total = -1e9

            for tag, tsc in top_tags:
                if best_sc - tsc > 8.0:
                    break
                sp = math.log1p(sr_spot_tot[tag] * 0.5 + spot_hist[tag] * 2.0 + batch_spot[tag] * 2.0) * 0.9

                cand_umis = [(umi, 0.0)]
                if (tag, umi) in committed:
                    cand_umis[0] = (umi, 4.5 + 0.5 * math.log1p(committed[(tag, umi)]))
                elif (tag, umi) in sr_exact:
                    cand_umis[0] = (umi, 4.0 + 0.6 * math.log1p(sr_exact[(tag, umi)]))

                for (ct, cu), ccnt in committed.items():
                    if ct == tag and cu != umi and _hamming(cu, umi) == 1:
                        cand_umis.append((cu, 2.2 + 0.4 * math.log1p(ccnt)))

                for su, scnt in sr_by_tag.get(tag, ()):
                    if su != umi and _hamming(su, umi) == 1:
                        cand_umis.append((su, 1.5 + 0.5 * math.log1p(scnt)))

                for cu, ubonus in cand_umis:
                    tot = tsc + sp + ubonus
                    if tot > best_total:
                        best_total = tot
                        best_key = (tag, cu)

            if best_key is not None:
                raw_groups[best_key].append(m)

        by_tag = defaultdict(list)
        for (tag, umi), items in raw_groups.items():
            by_tag[tag].append((len(items), umi, items))

        final_dict = {}
        for tag, entries in by_tag.items():
            entries.sort(key=lambda x: (-x[0], x[1]))
            kept = []
            for cnt, umi, items in entries:
                merged = False
                if (tag, umi) not in committed and (tag, umi) not in sr_exact:
                    for k_entry in kept:
                        if _hamming(k_entry[0], umi) == 1 and len(k_entry[1]) >= max(2, 2 * cnt - 1):
                            k_entry[1].extend(items)
                            merged = True
                            break
                if not merged:
                    kept.append([umi, list(items)])
            for umi, items in kept:
                items.sort(key=lambda x: x.read_id)
                final_dict[(tag, umi)] = items
                committed[(tag, umi)] += len(items)
                spot_hist[tag] += len(items)

        return final_dict
