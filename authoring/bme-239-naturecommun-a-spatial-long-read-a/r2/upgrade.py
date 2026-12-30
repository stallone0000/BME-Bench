from pathlib import Path
p=Path('tests/sim.py')
s=p.read_text()
s=s[:s.index('LIMITS:')]+'''REGIME_ORDER = ["wash", "burst", "crowd", "reload"]
METRIC_ORDER = ["spatial", "family", "phantom", "lost_rep", "escape"]
PANELS = 9
LIMITS = {r:dict.fromkeys(METRIC_ORDER, .1) for r in REGIME_ORDER+["pooled"]}

# Each row specifies capture, short-only load, error scale, hotspot rate,
# clipping schedule, and recombinant copies per authentic read by interval.
STRESS = {
    "wash": (.78, 1.15, 1., .22, (.09,.39,.65,.76), (.05,.12,.19,.28)),
    "burst": (.80, 1., 1.62, .20, (.30,.49,.50,.26), (.24,.08,.22,.12)),
    "crowd": (.66, 1.3, 1.15, .42, (.33,.49,.35,.52), (.16,.22,.10,.28)),
    "reload": (.75, 2.6, 1.12, .24, (.67,.10,.69,.09), (.26,.06,.28,.08)),
}


def config(regime):
    capture, load, scale, hot, clip, switches = STRESS[regime]
    return dict(n_tags=64, group_size=8, close_left_prob=.84,
                n_genes=5 if regime=="crowd" else 9,
                n_mols=800, depth_mean=3.45, sr_capture=capture,
                sr_unmatched_ratio=load, sr_err_rate=.18,
                spatial_alpha=.21 if regime=="crowd" else .34,
                clip_profiles=[(p,.14,.09) for p in clip],
                sub_rate=.017*scale, ins_rate=.006*scale, del_rate=.007*scale,
                end_mult=1.8, tail_mult=2., shorten_prob=.48,
                exon_loss_prob=.27, close_umi_prob=.22, hot=hot, switches=switches)


'''+s[s.index('def rc('):]
s=s.replace('REGIME_CONFIGS[regime]','config(regime)').replace('710239','8159237').replace('(0.35 if regime == "crowd" else 0.22)','cfg["hot"]')
s=s.replace('    for m in molecules:\n        if rng.random()', '''    # Size-selected terminal fragments. A local fragmentation preference
    # shifts the entire distribution of observed starts for a gene.
    offsets = {g:int(rng.integers(50, 186)) for g in gene_ids}
    starts = {g:{} for g in gene_ids}
    by_gene = {g:[] for g in gene_ids}
    def mark(g, key, iso):
        width = offsets[g] + rng.normal(0, 9)
        if rng.random() < .07:
            width = rng.uniform(30, 206)
        starts[g][key] = iso[-1][1] - int(np.clip(width, 25, 210))

    for m in molecules:
        by_gene[m["gene"]].append(m)
        if rng.random()''')
s=s.replace('            sr_keys_by_gene[g][(tag, umi)] = cnt','            sr_keys_by_gene[g][(tag, umi)] = cnt\n            mark(g, (tag, umi), m["iso"])',1)
s=s.replace('    for g in gene_ids:\n        existing', '''            tmpl = gene_isos[g][int(rng.integers(len(gene_isos[g])))]
            mark(g, (tag, umi), sample_molecule_extent(rng, tmpl, cfg["hot"]))

    for g in gene_ids:
        existing''')
s=s.replace('                    sr_keys_by_gene[g][(tag, err_umi)]', '                    starts[g][tag, err_umi] = starts[g][tag, umi]\n                    sr_keys_by_gene[g][(tag, err_umi)]')
i=s.index('    for m in molecules:',s.index('    batches_raw:'))
j=s.index('            blocks = sample_read_blocks',i)
k=s.index('    batches: List',j)
import textwrap
s=s[:i]+'''    # A recombinant uses a donor cassette and a different insert from
    # the same gene. The donor need not yet have a clean long observation.
    jobs = [[] for _ in range(4)]
    for m in molecules:
        for b in m["batches"]:
            jobs[b].append((m, m))
    for b_idx, batch in enumerate(jobs):
        count = round(len(batch)*cfg["switches"][b_idx])
        for _ in range(count):
            donor = molecules[int(rng.integers(n_mols))]
            options = by_gene[donor["gene"]]
            if len(options)<2:
                continue
            acceptor = donor
            while acceptor is donor:
                acceptor = options[int(rng.integers(len(options)))]
            batch.append((donor, acceptor))
        for donor, acceptor in batch:
            g, tag, umi = donor["gene"], donor["tag"], donor["umi"]
            iso = acceptor["iso"]
            ref = gene_refs[g]
            # A polymerase substitution predates base-quality measurement.
            seq_umi = mutate_one_base_umi(rng, umi) if rng.random()<.055 else umi
'''+s[j:k].replace('                umi,','                seq_umi,').replace('"truth": (g, tag, umi),','"truth": (g, tag, umi) if donor is acceptor else (g, None, None),')+s[k:]
s=s.replace('        "regime": regime,','        "regime": regime,\n        "starts": starts,')
s=s.replace('        true_fams.setdefault','        if tkey[1] is None:\n            continue\n        true_fams.setdefault')
s=s.replace('    identity_wrong = 0','    artifacts = escaped = 0').replace('        if pk is None:', '''        if tk[1] is None:
            artifacts += 1
            escaped += int(pk is not None)
            continue
        if pk is None:''').replace('            identity_wrong += 1\n','').replace('            if pk != tk:\n                A = true_sets[tk]','            A = true_sets[tk]')
s=s.replace('    return {\n        "spatial"', '    n_reads -= artifacts\n    return {\n        "spatial"').replace('"identity": identity_wrong / n_reads','"escape": escaped / artifacts')
s=s.replace('List[Tuple[int, str, str]]','List[Tuple[int, str | None, str | None]]')
# Generate independent confidence draws in one vector.
s=s.replace('    r_ins = rng.random(n)','    r_ins = rng.random(n)\n    correct_q = rng.integers(9, 24, size=n).tolist()').replace('out_quals.append(int(rng.integers(9, 24)))','out_quals.append(correct_q[i])')
p.write_text(s)
