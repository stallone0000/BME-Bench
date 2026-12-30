from pathlib import Path
def replace(p, a,b):
 f=Path(p)
 s=f.read_text()
 assert a in s,a
 f.write_text(s.replace(a,b))
replace('environment/src/engine.hpp','    unsigned refresh=0;', '''    unsigned refresh=0;
    // Release cohorts for the two mutable feeds. Default cohort is 0.
    std::array<std::array<unsigned,512>,3> cohort{};
    unsigned revision=0;
    std::array<Layout,4> cache; // optional persistent storage''')
replace('environment/src/main.cpp','    for (auto& bank : engine.sources)', '''    for (unsigned s=1;s<=2;s++)
        for (unsigned b=0;b<B;b++) std::cin >> engine.cohort[s][b];
    for (auto& bank : engine.sources)''')
replace('environment/src/main.cpp','if (epoch) std::cin >> refresh;', 'if (epoch) std::cin >> refresh >> engine.revision;')
replace('environment/smoke.sh',r'2 1 4\n',r'2 1 4\n0 1 1 0\n')
p='tests/workloads.py'
replace(p,'refresh, queries, steps):','refresh, queries, steps, cohort=None, revision=0):')
replace(p,'header = [f"{B} {steps} {loss}"] + sum(banks, [])','''roster = [0]*(2*B) if cohort is None else cohort[1]+cohort[2]
        assert len(roster)==2*B and set(roster)<={0,1}
        header = [f"{B} {steps} {loss}", " ".join(map(str,roster))] + sum(banks, [])''')
replace(p,'[str(refresh)] + banks[refresh]', '[str(refresh), str(revision)] + banks[refresh]')
s=Path(p).read_text()
s=s.replace('384, 4, 0.98','448, 4, 0.90').replace('384, 4, 0.95','448, 4, 0.89').replace('384, 5, 0.74','448, 5, 0.69').replace('379, 5, 0.75','443, 5, 0.69').replace('B=379','B=443').replace('512, 4, 0.86','464, 4, 0.88').replace('B=512, Q=2050','B=464, Q=2050')
s=s[:s.index('        seed = offset +')] + '''        seed = offset + 2030321 + idx * 1237
        rng = random.Random(seed)
        base, initial = generate(seed, B, L, scale, losses)
        banks = [base, ["-"]*B, ["-"]*B]
        cohort = [[], [], []]
        for s in [1,2]:
            cohort[s] = [b%2 for b in range(B)]
            rng.shuffle(cohort[s])
        steps = []
        prev = initial
        # One feed can revise the same cohort twice, or switch sites.
        schedule = [(0,1,1,0),(1,1,1,0),(1,0,0,1),(0,1,1,0),(1,0,1,0),(1,0,0,1)][idx]
        for e, r in enumerate((0,) + order):
            rev = schedule[e-1] if r else 0
            old = [row.copy() for row in banks]
            for s in ([r] if r else [1, 2]):
                for c in ([rev] if r else [0,1]):
                    ids = [b for b in range(B) if cohort[s][b]==c]
                    ratio = rng.uniform(.421,.439)
                    layer, _ = generate(seed+500+e*31+s*7+c, len(ids), L, scale*ratio, losses)
                    for b,token in zip(ids,layer,strict=True):
                        banks[s][b] = token
                    for i,b in enumerate(rng.sample(ids,len(ids)//5)):
                        donor = banks[3-s][b] if i%3 and banks[3-s][b]!="-" else base[b]
                        parts = [p for p in donor.split("*") if len(p)>=5]
                        if parts:
                            banks[s][b] += "*" + rng.choice(parts)
                    if idx in (1,3):
                        for b in rng.sample(ids,len(ids)//64):
                            banks[s][b] = "-"
            if e:
                assert all(old[s][b]==banks[s][b] for s in range(3) for b in range(B)
                           if s!=r or cohort[s][b]!=rev)
''' +s[s.index('            merged = ',s.index('        seed = offset +')):]
s=s.replace('r, q, len(order) + 1))','r, q, len(order) + 1, cohort, rev))')
Path(p).write_text(s)
p='tests/grade.py'
replace(p,'prior, debt = {}, 0','prior, debt = {}, []')
replace(p,'for _ in range(count(128)):', '''seen = set()
                reads = [0]*3
                for idx in range(count(128)):''')
replace(p,'                    count(5)','                    reads[idx%3] += count(5)')
replace(p,'panel_img in active','panel_img in seen')
replace(p,'active[panel_img] = bits','''seen.add(panel_img)
                    active[idx%3,panel_img] = bits''')
s=Path(p).read_text()
s=s[:s.index('                retired = sum')] + '''                def delta(left, right):
                    return [sum(v for (d,k),v in left.items() if d==j and (d,k) not in right)
                            for j in range(3)]
                retired = delta(prior,active)
                debt = debt[-2:]+[retired]
                aud["layout_digest"] = commit
                aud["retired"] = retired
                aud["uploaded"] = delta(active,prior)
                aud["channel_reads"] = reads
                assert sum(reads)==aud["sum_h"]
                aud["pinned"] = list(map(sum,zip(*debt)))
                aud["quarantine"] = 3*max(aud["pinned"])
                aud["transfer"] = 3*max(aud["uploaded"])
                aud["traffic"] = 192*max(reads)
                prior = active
''' + s[s.index('                fingerprints.append'):]
s=s.replace('64 * avg("sum_h", "B")','avg("traffic", "B")').replace('        "quarantine_peak": max','        "transfer": sum(Fraction(x["transfer"],x["E"]) for x in history[1:]) / (n-1),\n        "quarantine_peak": max').replace('"false_dispatches", "quarantine_peak")','"false_dispatches", "quarantine_peak", "transfer")').replace('"2.03")','"2.03", "0.60")').replace('"2.08")','"2.08", "0.65")')
Path(p).write_text(s)
p='tests/unit_antibypass.cpp'
replace(p,'    const auto saved_refresh', '    const auto saved_cohort = h_check.cohort;\n    const auto saved_refresh')
replace(p,'h_check.refresh != saved_refresh ||','h_check.refresh != saved_refresh ||\n        h_check.cohort != saved_cohort || h_check.revision != 0 ||')
