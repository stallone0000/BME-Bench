"""Independent Bayesian calibration solver (Filter)."""
import math
from collections import defaultdict, Counter
from families import UMIFilter
from caller import align_banded, _sub_ll


def _hamming(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


class Filter(UMIFilter):
    def __init__(self):
        super().__init__()
        self.state = {}

    @staticmethod
    def _iso_key(exons):
        juncs = tuple((exons[i][1], exons[i + 1][0]) for i in range(len(exons) - 1))
        return (exons[-1][1], juncs)

    @staticmethod
    def _compat(iso1, iso2, tol=10):
        e1, j1 = iso1
        e2, j2 = iso2
        if abs(e1 - e2) > tol:
            return False
        k = min(len(j1), len(j2))
        return j1[-k:] == j2[-k:]

    def _get_gene_state(self):
        g = self.gene
        if g not in self.state:
            sr_dict = {(t, u): c for t, u, c in self.short_reads}
            sr_by_tag = defaultdict(list)
            sr_tag_mass = defaultdict(float)
            for (t, u), c in sr_dict.items():
                sr_by_tag[t].append((u, c))
                sr_tag_mass[t] += math.log1p(c)
            self.state[g] = {
                "sr_dict": sr_dict,
                "sr_by_tag": sr_by_tag,
                "sr_tag_mass": sr_tag_mass,
                "fstarts": dict(self.fragment_starts) if self.fragment_starts else {},
                "committed": {},
                "d_samples": [],
                "d_pref": None,
                "tag_counts": defaultdict(int),
            }
        return self.state[g]

    @staticmethod
    def _score_umi_vs_obs(umi_seg, umi_q, target_u):
        if len(umi_seg) == 9:
            diffs = 0
            ll_seq = 0.0
            for a, b, oq in zip(umi_seg, target_u, umi_q):
                if a != b:
                    diffs += 1
                    ll_seq += _sub_ll(a, b, oq)
                elif oq < 9:
                    ll_seq -= 2.5
            if diffs == 1:
                ll_pcr = -3.3
                if ll_pcr > ll_seq:
                    ll_seq = ll_pcr
            if diffs <= 2:
                return ll_seq
            return align_banded(umi_seg, umi_q, target_u, False)
        return align_banded(umi_seg, umi_q, target_u, False)

    def _estimate_d_pref(self, st, batch_prelim):
        fstarts = st["fstarts"]
        if not fstarts:
            return None
        samples = list(st["d_samples"])
        for m, kept_tags, top_u, top_u_ll, umi_seg, umi_q, lsc in batch_prelim:
            if len(kept_tags) == 1 or (len(kept_tags) >= 2 and kept_tags[1][0] < -3.0):
                tag = kept_tags[0][1]
                if (tag, top_u) in fstarts and len(umi_seg) == 9:
                    d = m.corrected_exons[-1][1] - fstarts[(tag, top_u)]
                    if 20 <= d <= 215:
                        samples.append(d)
        if len(samples) < 4:
            return st["d_pref"]
        samples.sort()
        best_cnt = -1
        best_med = samples[len(samples) // 2]
        for i, v in enumerate(samples):
            j = i
            while j < len(samples) and samples[j] <= v + 28:
                j += 1
            if j - i > best_cnt:
                best_cnt = j - i
                best_med = samples[(i + j) // 2]
        st["d_pref"] = best_med
        return best_med

    def _fstart_ll(self, st, key, end_pos):
        fstarts = st["fstarts"]
        d_pref = st["d_pref"]
        if not fstarts or key not in fstarts:
            return 0.0
        d = end_pos - fstarts[key]
        if d < 18 or d > 218:
            return -6.0
        if d_pref is None:
            return 0.5
        z = (d - d_pref) / 14.5
        p_gauss = 0.88 * math.exp(-0.5 * z * z) / (14.5 * 2.5066)
        p_unif = 0.12 / 185.0
        p_null = 1.0 / 260.0
        return math.log((p_gauss + p_unif) / p_null)

    def _construct_umi_dict(self, molecule_list):
        st = self._get_gene_state()
        sr_dict = st["sr_dict"]
        sr_by_tag = st["sr_by_tag"]
        sr_tag_mass = st["sr_tag_mass"]
        fstarts = st["fstarts"]
        committed = st["committed"]

        batch_prelim = []
        for m in molecule_list:
            kept_tags, top_u, top_u_ll, umi_seg, umi_q, lsc = m.evidence
            batch_prelim.append((m, kept_tags, top_u, top_u_ll, umi_seg, umi_q, lsc))
        d_pref = self._estimate_d_pref(st, batch_prelim)

        comm_by_tag = defaultdict(list)
        for (t, u) in committed:
            comm_by_tag[t].append(u)

        batch_umis_by_tag = defaultdict(Counter)
        for m, kept_tags, top_u, top_u_ll, umi_seg, umi_q, lsc in batch_prelim:
            if kept_tags and len(umi_seg) == 9 and top_u_ll >= -0.5:
                batch_umis_by_tag[kept_tags[0][1]][top_u] += 1

        read_assignments = []
        for m, kept_tags, top_u, top_u_ll, umi_seg, umi_q, lsc in batch_prelim:
            if lsc < -1.0 or not kept_tags:
                continue
            iso = self._iso_key(m.corrected_exons)
            end_pos = iso[0]

            cand_scores = {}
            for t_ll, tag in kept_tags:
                tag_prior = 0.28 * math.log1p(sr_tag_mass.get(tag, 0.0) + 2.5 * st["tag_counts"].get(tag, 0))
                u_pool = {top_u}
                for cu in comm_by_tag.get(tag, ()):
                    u_pool.add(cu)
                sr_list = sr_by_tag.get(tag, ())
                if len(sr_list) <= 40:
                    for su, _ in sr_list:
                        u_pool.add(su)
                else:
                    s0, s1, s2 = umi_seg[:3], umi_seg[3:6], umi_seg[-3:]
                    for su, _ in sr_list:
                        if su[:3] == s0 or su[3:6] == s1 or su[-3:] == s2 or _hamming(top_u, su) <= 2:
                            u_pool.add(su)
                for bu, bcnt in batch_umis_by_tag.get(tag, {}).items():
                    if bcnt >= 2 or len(umi_seg) != 9:
                        u_pool.add(bu)

                for u in u_pool:
                    ull = self._score_umi_vs_obs(umi_seg, umi_q, u)
                    if ull < -7.5:
                        continue
                    key = (tag, u)
                    prior = tag_prior
                    comm_compat = None
                    if key in committed:
                        cinfo = committed[key]
                        med_end = sorted(cinfo["ends"])[len(cinfo["ends"]) // 2]
                        ok = abs(end_pos - med_end) <= 10 and any(
                            self._compat(iso, (med_end, cj), tol=10) for cj in cinfo["juncs"]
                        )
                        comm_compat = ok
                        if ok:
                            prior += 3.2 + 0.45 * math.log1p(cinfo["count"])
                        else:
                            prior += 1.8
                    elif key in sr_dict:
                        prior += 1.6 + 0.35 * math.log1p(sr_dict[key])
                    elif batch_umis_by_tag[tag].get(u, 0) >= 2:
                        prior += 1.2 + 0.3 * math.log1p(batch_umis_by_tag[tag][u])

                    fs_ll = self._fstart_ll(st, key, end_pos)
                    seq_sc = t_ll + ull
                    tot_sc = seq_sc + prior + 0.30 * max(-2.0, fs_ll)
                    cand_scores[key] = (tot_sc, seq_sc, fs_ll, comm_compat)

            if not cand_scores:
                continue
            ranked = sorted(cand_scores.items(), key=lambda x: (-x[1][0], x[0]))
            best_key, (best_tot, best_seq, best_fs, best_cc) = ranked[0]
            read_assignments.append((m, best_key, best_tot, best_seq, best_fs, best_cc, iso))

        by_key = defaultdict(list)
        for rec in read_assignments:
            by_key[rec[1]].append(rec)

        keys_by_tag = defaultdict(list)
        for k in by_key:
            keys_by_tag[k[0]].append(k)

        merged_into = {}
        for tag, tkeys in keys_by_tag.items():
            def key_strength(k):
                return (1 if k in committed else 0, len(by_key[k]), sr_dict.get(k, 0), k[1])
            tkeys.sort(key=key_strength, reverse=True)
            for k in tkeys:
                if k in committed or len(by_key[k]) >= 2 or sr_dict.get(k, 0) >= 4:
                    continue
                rec = by_key[k][0]
                iso = rec[6]
                best_p = None
                best_ps = -1e9
                for p in tkeys:
                    if p == k or p in merged_into:
                        continue
                    if _hamming(k[1], p[1]) != 1:
                        continue
                    p_iso = by_key[p][0][6]
                    if not self._compat(iso, p_iso, tol=10):
                        continue
                    p_str = (2.5 if p in committed else 0.0) + len(by_key[p]) + (1.5 if sr_dict.get(p, 0) >= 2 else 0.0)
                    k_str = len(by_key[k]) + (1.5 if sr_dict.get(k, 0) >= 2 else 0.0)
                    if p_str > k_str and p_str > best_ps:
                        best_ps = p_str
                        best_p = p
                if best_p is not None:
                    merged_into[k] = best_p

        final_groups = defaultdict(list)
        for k, recs in by_key.items():
            final_groups[merged_into.get(k, k)].extend(recs)

        out = {}
        for key, recs in final_groups.items():
            if key in committed:
                cinfo = committed[key]
                med_end = sorted(cinfo["ends"])[len(cinfo["ends"]) // 2]
                kept = []
                for rec in recs:
                    m, _, _, _, fs_ll, _, iso = rec
                    if abs(iso[0] - med_end) <= 10 and any(self._compat(iso, (med_end, cj), tol=10) for cj in cinfo["juncs"]):
                        kept.append(rec)
                if kept:
                    out[key] = [r[0] for r in kept]
                    for r in kept:
                        cinfo["ends"].append(r[6][0])
                        cinfo["juncs"].add(r[6][1])
                        cinfo["count"] += 1
                    st["tag_counts"][key[0]] += len(kept)
            else:
                clusters = []
                for rec in recs:
                    iso = rec[6]
                    placed = False
                    for cl in clusters:
                        if self._compat(iso, cl[0][6], tol=10):
                            cl.append(rec)
                            placed = True
                            break
                    if not placed:
                        clusters.append([rec])

                def cl_score(cl):
                    mean_end = sum(r[6][0] for r in cl) / len(cl)
                    fs = self._fstart_ll(st, key, mean_end)
                    return len(cl) * 1.6 + fs * 1.3

                clusters.sort(key=cl_score, reverse=True)
                best_cl = clusters[0]
                mean_end = sum(r[6][0] for r in best_cl) / len(best_cl)
                fs = self._fstart_ll(st, key, mean_end)

                reject = False
                if key in fstarts:
                    d = mean_end - fstarts[key]
                    if (d < 18 or d > 218) and len(best_cl) <= 2:
                        reject = True
                    elif d_pref is not None and len(best_cl) == 1:
                        if abs(d - d_pref) > 58:
                            reject = True
                    elif d_pref is not None and len(best_cl) == 2:
                        if abs(d - d_pref) > 78:
                            reject = True
                if not reject:
                    if len(best_cl) == 1 and key not in sr_dict and best_cl[0][3] < -6.5:
                        reject = True

                if not reject:
                    out[key] = [r[0] for r in best_cl]
                    committed[key] = {
                        "ends": [r[6][0] for r in best_cl],
                        "juncs": set(r[6][1] for r in best_cl),
                        "count": len(best_cl),
                    }
                    st["tag_counts"][key[0]] += len(best_cl)
                    if key in fstarts:
                        d = mean_end - fstarts[key]
                        if 20 <= d <= 215:
                            st["d_samples"].append(d)

        return {k: sorted(v, key=lambda m: m.read_id) for k, v in out.items()}
