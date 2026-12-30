from pathlib import Path
import hashlib,re
p=Path('tests/verify.py')
s=Path('../../easy-pool/'+p.resolve().parents[1].name+'__round-0/tests/verify.py').read_text()
for f in ('main.cpp','family.hpp'):
 s=re.sub(f'"{f}": ".*"', f'"{f}": "{hashlib.sha256((Path("environment")/f).read_bytes()).hexdigest()}"',s)
s=s[:s.index('LIMITS =')] + '''LIMITS = {
    "Pooled": (.16,.23,.10,.10),
    1: (.16,.23,.10,.10),
    2: (.16,.23,.10,.10),
    3: (.16,.23,.10,.10),
    4: (.16,.23,.10,.10),
}

# mode, deletion fraction, depth exposure, scaffold switch, leakage,
# tag error, clip fraction, split, alias, read observations per site, sample weights
REGIMES = {
    1: ("homopolymer_indel", .55, (2,5), (.01,.06), (.02,.09),
        (.01,.07), .16, (.03,.12), (.015,.075), (2.0,3.5), (1,1,1,1)),
    2: ("clipped_breakpoint", .44, (4,8), (.025,.10), (.02,.08),
        (.02,.10), .67, (.10,.35), (.02,.09), (2.4,3.9), (1,1,1,1)),
    3: ("sv_mixed", .53, (3,6), (.005,.035), (.015,.065),
        (.01,.05), .22, (.01,.08), (.04,.12), (2.0,3.6), (1,1,4,4)),
    4: ("mixed", .50, (3,7), (.015,.07), (.035,.10),
        (.03,.12), .23, (.05,.22), (.025,.085), (2.0,3.3), (3,3,1,1)),
}

''' + s[s.index('ALPH ='):]
s=s.replace('BLOCKS_PER_GROUP = 800','BLOCKS_PER_GROUP = 2400').replace('20261230','47182053')
s=s[:s.index('def generate_block')] + '''def poisson(rng, mu):
    p, stop, count = rng.random(), math.exp(-mu), 0
    while p > stop:
        count += 1
        p *= rng.random()
    return count


def generate_block(rng, cfg, boundary=None):
    mode, deletion, exp_range, switches, leakage, errors, clip, split, alias, coverage, weights = cfg
    n = rng.randint(9, 12) if boundary is None else boundary[0]
    m = round(n * 4 * rng.uniform(*coverage) / 2.22) if boundary is None else boundary[1]
    freq = [round(rng.uniform(.18, .82), 4) for _ in range(n)]
    paths = ["".join("1" if rng.random() < f else "0" for f in freq) for _ in range(4)]
    u, v = rng.randrange(2), rng.randrange(2)
    pairs = ((0, 1), (2, 3), (0, 2), (u, 2 + v))
    tmpl, retention, orientation = [], [], []
    lines = [f"{n} {m}"]
    z = [rng.randrange(2) for _ in pairs]
    for i in range(n):
        ref, alt = make_templates(rng, mode)
        if boundary:
            length = boundary[2]
            ref = "".join(rng.choices(ALPH, k=length))
            alt = rng.choice(ALT_MAP[ref[0]]) + ref[1:]
        tmpl.append((ref, alt))
        change = -1 if rng.random() < deletion else 1
        r = round(rng.uniform(.08, .34) if change < 0 else rng.uniform(1.45, 2.0), 4)
        retention.append(r)
        leak = round(rng.uniform(*leakage), 4)
        row = [freq[i], ref, alt, change, r, leak]
        for s, pair in enumerate(pairs):
            exposure = round(rng.uniform(*exp_range), 4)
            flip = round(rng.uniform(*switches), 4) if i else 0
            if i and rng.random() < .055:
                flip = .5
            z[s] ^= int(rng.random() < flip)
            cn = [1 + change * int(paths[pair[b ^ z[s]]][i]) for b in range(2)]
            row += [exposure, flip]
            for b in range(2):
                mu = .15 + exposure * ((1-leak) * cn[b] + leak * cn[1-b])
                row.append(poisson(rng, mu))
        orientation.append(z[:])
        lines.append(" ".join(map(str, row)))

    for _ in range(m):
        s = rng.choices(range(4), weights)[0]
        pair = pairs[s]
        k = rng.choices((1, 2, 3), (.18, .42, .40))[0]
        last = rng.randrange(k-1, n)
        sites = list(range(last-k+1, last+1))
        if k == 2 and last >= 2 and rng.random() < .55:
            sites[0] -= 1
        sp = round(rng.uniform(*split), 4)
        err = round(rng.uniform(*errors), 4)
        if boundary:
            sp, err = boundary[3:5]

        def source(segment):
            w = [math.prod(retention[i] if paths[h][i] == "1" else 1 for i in segment) for h in pair]
            return int(rng.random() * sum(w) >= w[0])

        if rng.random() < sp:
            origins = [source([i]) for i in sites]
        else:
            origins = [source(sites)] * k
        tag = origins[-1] ^ orientation[last][s] ^ int(rng.random() < err)
        row = [s, sp, tag, err, k]
        for i, h in zip(sites, origins):
            al = round(rng.uniform(*alias), 4)
            sub = round(rng.uniform(.012, .075), 4)
            gap = round(rng.uniform(.22, .49) if mode == "homopolymer_indel" else rng.uniform(.06, .24), 4)
            if boundary:
                al, sub, gap = boundary[5:]
            b = int(paths[pair[h]][i]) ^ int(rng.random() < al)
            anchor = rng.choice((-1, 1)) * rng.randint(2, min(map(len, tmpl[i]))) if rng.random() < clip else 0
            obs = sample_obs_seq(rng, tmpl[i][b], anchor, gap, sub)
            row += [i, al, sub, gap, anchor, obs]
        lines.append(" ".join(map(str, row)))
    return "\\n".join(lines), (n, paths, u, v)


def generate_boundary_suite(seed):
    rng = random.Random(seed)
    cases = []
    for i in range(24):
        spec = ((3, 16, 6)[i % 3], (1, 240, 18, 56)[i % 4],
                (4, 14, 128, 24, 12)[i % 5], i % 2, (0, .5, .1)[i % 3],
                (0, .5, .08)[i % 3], .02 if i % 2 else 0, .25 if i % 2 else 0)
        cases.append(generate_block(rng, REGIMES[1+i%4], spec))
    return "\\n".join(t for t, _ in cases) + "\\n", [meta[0] for _, meta in cases]


''' +s[s.index('def run_caller_limited'):]
s=s.replace('range(1, 13)','range(1, 5)').replace('12 disjoint regimes x 800','4 disjoint regimes x 2400').replace('(n, freqs, uncover_last)', 'n')
s=s[:s.index('                if uncover_last:')]+s[s.index('    add_case("boundary_and_determinism", "boundary_24_valid_and_invariants", b_valid'):]
s=s.replace('extra = fout.readline()', 'extra = fout.read()').replace('if extra.strip():','if extra:')
s=s.replace('    metrics["output_bytes"]', '    if exec_ok:\n        metrics["output_sha256"] = sha256_file(main_out_path)\n    metrics["output_bytes"]')
p.write_text(s)
