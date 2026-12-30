#!/usr/bin/env python3
"""Independent hidden workload generator for streaming multi-tile PairHMM verification."""
import random
from pathlib import Path

BASES = "ACGT"

REGIME_NAMES = [
    "R01_germline_indel_flanks",
    "R02_somatic_subclone_emergence",
    "R03_str_tandem_repeat_locus",
    "R04_deep_underflow_long_reads",
    "R05_masked_N_ambiguous_panel",
    "R06_tight_cache_eviction",
    "R07_multimodal_length_stragglers",
    "R08_cyclic_allele_recurrence",
    "R09_homopolymer_duplicate_panel",
    "R10_gradual_drift_turnover",
    "R11_extreme_read_seam_edges",
    "R12_large_high_density_panel",
]


def rand_seq(rng: random.Random, length: int, n_prob: float = 0.0) -> str:
    out = []
    for _ in range(length):
        if n_prob > 0.0 and rng.random() < n_prob:
            out.append("N")
        else:
            out.append(BASES[rng.randrange(4)])
    return "".join(out)


def mutate_flank(rng: random.Random, template: str, target_len: int,
                 snps: int = 6, n_prob: float = 0.0,
                 motif: str | None = None, from_left: bool = True) -> str:
    s = list(template)
    diff = target_len - len(s)
    if diff > 0:
        ins_pos = rng.randrange(max(1, len(s) // 4), max(2, (3 * len(s)) // 4))
        if motif:
            ins = (motif * ((diff // len(motif)) + 2))[:diff]
        else:
            ins = rand_seq(rng, diff, n_prob)
        s[ins_pos:ins_pos] = list(ins)
    elif diff < 0:
        del_len = -diff
        max_start = max(1, len(s) - del_len - 4)
        del_pos = rng.randrange(max(1, len(s) // 5), max(2, min(max_start, (3 * len(s)) // 4)))
        del s[del_pos:del_pos + del_len]
    while len(s) < target_len:
        s.insert(len(s) // 2, BASES[rng.randrange(4)])
    if len(s) > target_len:
        s = s[:target_len]
    edge_idx = (len(s) - 1) if from_left else 0
    for k in range(snps):
        if k == 0:
            pos = edge_idx
        elif k == 1 and len(s) > 4:
            pos = (len(s) - 2) if from_left else 1
        else:
            pos = rng.randrange(len(s))
        if n_prob > 0.0 and rng.random() < n_prob * 3.0:
            s[pos] = "N"
        else:
            choices = [b for b in BASES if b != s[pos]]
            s[pos] = choices[rng.randrange(len(choices))]
    return "".join(s)


def make_reads(rng: random.Random, base_hap: str, read_lens: list[int],
               q_range=(18, 38), id_range=(22, 40), gap_range=(6, 14),
               err_rate: float = 0.03, n_prob: float = 0.0,
               force_mismatch: bool = False) -> list[tuple[str, str, str, str, str]]:
    reads = []
    n = len(base_hap)
    for m in read_lens:
        if m <= n:
            start = rng.randrange(0, n - m + 1)
            rseq = list(base_hap[start:start + m])
        else:
            rseq = list(base_hap) + list(rand_seq(rng, m - n, n_prob))
        for i in range(m):
            if force_mismatch:
                if rng.random() < 0.85:
                    choices = [b for b in BASES if b != rseq[i]]
                    rseq[i] = choices[rng.randrange(len(choices))]
            elif n_prob > 0.0 and ((i in (0, 127, 128, m - 1) and rng.random() < 0.35) or rng.random() < n_prob):
                rseq[i] = "N"
            elif rng.random() < err_rate:
                choices = [b for b in BASES if b != rseq[i]]
                rseq[i] = choices[rng.randrange(len(choices))]
        qs = "".join(chr(33 + rng.randint(*q_range)) for _ in range(m))
        inss = "".join(chr(33 + rng.randint(*id_range)) for _ in range(m))
        dels = "".join(chr(33 + rng.randint(*id_range)) for _ in range(m))
        gaps = "".join(chr(33 + rng.randint(*gap_range)) for _ in range(m))
        reads.append(("".join(rseq), qs, inss, dels, gaps))
    return reads


BASE_SEED = 705832

def generate_regime_stream(regime_idx: int, stream_rep: int) -> dict:
    """Successive phased flanks around a complex variant interval."""
    j = regime_idx
    rng = random.Random(BASE_SEED + 1019*j + 251*stream_rep)
    read_lens = [[94,161], [63,129], [105,182], [256,241], [80,137], [48,194],
                 [34,219], [72,125], [115,143], [93,162], [4,127,128,129], [70,170]][j]
    nprob = 0.06 if j==4 else 0
    motif = {2:"CAG", 8:"A", 11:"ATGC"}.get(j)
    base = rand_seq(rng, 119, nprob)
    end = rand_seq(rng, 119, nprob)
    opts = dict(n_prob=nprob)
    if j==3:
        opts.update(q_range=(39,42),id_range=(41,44),gap_range=(15,16),force_mismatch=True)
    if j in (2,8):
        opts.update(q_range=(10,25),id_range=(5,19),gap_range=(1,6))
    reads = make_reads(rng,base+end,read_lens,**opts)
    # Family-specific SNPs and indels, with two independently evolving inner arms.
    def trunk(seq,d):
        u=list(mutate_flank(rng,seq,len(seq)+d,8,nprob,motif))
        for pos in rng.sample(range(12,78),6):
            u[pos]=rng.choice(BASES)
        return ''.join(u)
    families=[]
    for k in range(8):
        d = ([-6,6,-3,3][k%4] if j!=6 else [-21,18,21,-18][k%4])
        families.append((trunk(base,d),trunk(end[::-1],d)))
    schedule=[
        [0,1,2,3], [0,1,2,3], [0,1,2,4], [0,1,2,4], [0,1,5,4],
        [0,1,5,4], [6,1,5,4], [6,1,5,4], [6,7,5,4], [6,7,5,4]]
    if j in (1,4,11):
        schedule=[[0,1,2,3]]*3+[[0,1,4,5]]*3+[[6,7,4,5]]*4
    elif j in (2,7,8):
        schedule=[[0,1,2,3],[1,2,3,4],[0,2,3,4],[0,2,3,4],[0,2,5,4],
                  [0,2,5,4],[0,6,5,4],[0,6,5,4],[7,6,5,4],[7,6,5,4]]
    elif j in (5,9):
        schedule=[[0,1,2,3]]*2+[[0,1,2,4]]*3+[[0,1,5,4]]+[[6,1,5,4]]*2+[[6,7,5,4]]*2
    adapters = [[rand_seq(rng,18,nprob) for _ in range(2)] for _ in families]
    held={}
    def variants(t,sign,side,k):
        # Independent haplotypes carrying indels/SNVs at both interval edges.
        letters=list(BASES); rng.shuffle(letters)
        lens=[17,25,34,43]
        if j in (1,6,10): lens=[15,26,35,44]
        if j==2: lens=[17,26,35,44]
        out=[]
        ref=rand_seq(rng,48,nprob)
        for i,n in enumerate(lens):
            n+=sign
            piece=(motif*48 if motif else ref)[:n-2]
            piece=mutate_flank(rng,piece,n-2,3,nprob,motif)
            # Within a lineage, two subclades retain longer common sequence.
            arm=t+BASES[i%2]+adapters[k][(i%2)^side]+letters[i]+piece+BASES[i]
            if i == k%4 and ep%3 and (k,side) in held:
                arm=held[k,side]
            if i==k%4: held[k,side]=arm
            out.append(arm)
        return out
    epochs=[]
    links = [rand_seq(rng,rng.randrange(7,20),nprob) for k in families]
    for ep,group in enumerate(schedule):
        panel=[]
        flanks=[]
        for k in group:
            a,b=families[k]
            shift=rng.choice([-4,-2,2,4])
            l=variants(a,shift,0,k)
            r=variants(b,-shift,1,k)
            link=links[k]
            flanks.append((l,r,link))
            pairs=[(x,y) for x in range(4) for y in range(4)]
            missing=rng.sample(pairs,2)
            panel.extend(l[x]+link+r[y][::-1] for x,y in pairs if (x,y) not in missing)
        # Recombinant candidates bridge panels. Sparse private branches last one epoch.
        for i,(l,r,link) in enumerate(flanks):
            panel.append(rng.choice(l)+link+rng.choice(flanks[(i+1)%4][1])[::-1])
        chim_l=trunk(base,0)
        chim_r=trunk(end[::-1],0)
        cl=[chim_l+rand_seq(rng,w,nprob) for w in (39,62)]
        cr=[chim_r+rand_seq(rng,w,nprob) for w in (44,65)]
        panel.extend(x+y[::-1] for x in cl for y in cr)
        if j in (8,11):
            panel.extend(rng.sample(panel,2))
        rng.shuffle(panel)
        epochs.append(panel)
    return dict(R=len(reads), E=len(epochs), K_cap=8 if j==5 else 10,
                reads=reads, epochs=epochs)


def generate_stress_edge_streams() -> list[dict]:
    """Adversarial numerical, tile-seam, underflow, N-base, duplicate, and boundary suite."""
    rng = random.Random(1369991)
    streams = []

    r1_lens = [1, 2, 3, 4, 127, 128, 129, 256]
    reads1 = []
    for m in r1_lens:
        seq = rand_seq(rng, m, n_prob=0.1)
        qs = "".join(chr(33 + rng.randint(4, 42)) for _ in range(m))
        inss = "".join(chr(33 + rng.randint(5, 44)) for _ in range(m))
        dels = "".join(chr(33 + rng.randint(5, 44)) for _ in range(m))
        gaps = "".join(chr(33 + rng.randint(1, 16)) for _ in range(m))
        reads1.append((seq, qs, inss, dels, gaps))
    h512 = rand_seq(rng, 512, n_prob=0.05)
    streams.append({
        "R": len(reads1), "E": 3, "K_cap": 1, "reads": reads1,
        "epochs": [
            ["AC", "GT", "AN", "NA", "ATG", "CGTA", h512, h512],
            ["AC", "NN", "CC", "GTT", h512[:256] + h512[256:]],
            ["AC", "GT", "TT", "ACGTACGT", h512],
        ],
    })

    m = 256
    reads2 = [
        ("A" * m, chr(33 + 42) * m, chr(33 + 44) * m, chr(33 + 44) * m, chr(33 + 16) * m),
        ("C" * m, chr(33 + 42) * m, chr(33 + 44) * m, chr(33 + 44) * m, chr(33 + 1) * m),
    ]
    hap_all_g = "G" * 300
    hap_all_t = "T" * 300
    hap_n_mid = ("G" * 149) + "NN" + ("T" * 149)
    streams.append({
        "R": 2, "E": 2, "K_cap": 4, "reads": reads2,
        "epochs": [
            [hap_all_g, hap_all_t, hap_n_mid, hap_all_g],
            [hap_all_g, hap_n_mid, "A" * 150 + "T" * 150],
        ],
    })

    reads3 = []
    for ml in [65, 128, 129, 255]:
        seq = ("A" * (ml // 2)) + ("T" * (ml - ml // 2))
        reads3.append((seq, chr(33 + 20) * ml, chr(33 + 5) * ml, chr(33 + 5) * ml, chr(33 + 1) * ml))
    ep3_0 = [("A" * (140 + k)) + ("T" * (140 + j)) for k in range(0, 12, 3) for j in range(0, 12, 3)]
    ep3_1 = ep3_0[:8] + [("A" * 146) + ("C" * 8) + ("T" * 146), ("N" * 200)]
    streams.append({
        "R": len(reads3), "E": 2, "K_cap": 96, "reads": reads3,
        "epochs": [ep3_0, ep3_1],
    })

    reads4 = make_reads(rng, rand_seq(rng, 200), [32, 128, 129, 200])
    L4 = [rand_seq(rng, 90 + i) for i in range(4)]
    R4 = [rand_seq(rng, 90 + i) for i in range(4)]
    ep4_base = [l + r for l in L4 for r in R4]
    streams.append({
        "R": len(reads4), "E": 12, "K_cap": 8, "reads": reads4,
        "epochs": [list(ep4_base) for _ in range(12)],
    })
    return streams


def generate_causality_and_isolation_suites() -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    s0 = generate_regime_stream(0, 0)
    s1 = generate_regime_stream(5, 0)
    ca = dict(s0); ca["E"] = 4; ca["epochs"] = [list(e) for e in s0["epochs"][:4]]
    rng = random.Random(1367777)
    cb = dict(ca); cb["epochs"] = [list(e) for e in ca["epochs"][:3]] + [[rand_seq(rng, 320 + (i % 17)) for i in range(40)]]
    sa = dict(s0); sa["E"] = 3; sa["epochs"] = [list(e) for e in s0["epochs"][:3]]
    sb = dict(s1); sb["E"] = 3; sb["epochs"] = [list(e) for e in s1["epochs"][:3]]
    return [ca], [cb], [sa, sb], [sb, sa]


def write_streams(streams: list[dict], out_path: Path):
    lines = []
    for st in streams:
        lines.append(f"{st['R']} {st['E']} {st['K_cap']}")
        for rd in st["reads"]:
            lines.append(" ".join(rd))
        for haps in st["epochs"]:
            lines.append(str(len(haps)))
            lines.extend(haps)
    out_path.write_text("\n".join(lines) + "\n")


def generate_all(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    suite12 = [generate_regime_stream(r, rep) for r in range(12) for rep in range(2)]
    write_streams(suite12, out_dir / "suite12.in")
    write_streams(generate_stress_edge_streams(), out_dir / "stress_edge.in")
    ca, cb, oab, oba = generate_causality_and_isolation_suites()
    write_streams(ca, out_dir / "causal_a.in")
    write_streams(cb, out_dir / "causal_b.in")
    write_streams(oab, out_dir / "order_ab.in")
    write_streams(oba, out_dir / "order_ba.in")


if __name__ == "__main__":
    import sys
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/pairhmm_workloads")
    generate_all(target)
    print(f"Generated hidden workloads in {target}")
