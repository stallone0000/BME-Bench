from design import *
from freeze import write
import ast
assert len(data)==6
print(groups)
write(caps)
v=t/'tests/verify_bme216.py'
s=v.read_text()
i=s.index('FACE_LIMIT =')
s=s[:i]+'''# Exposure regimes overlap. Each has a separate ceiling for each measurement.
EXPOSURES = {
    "Low slip": (1, 2, 4),
    "High slip": (3, 5),
    "Strong attenuation": (2, 5),
    "Mild attenuation": (1, 3, 4),
    "High precision": (1, 2, 3),
}


def exposure_scores(blocks):
    ordered = [blocks[spec.name] for spec in REGIME_SPECS]
    return {name: {k: sum(ordered[i-1][k] for i in indices)/len(indices)
                   for k in POOLED_LIMITS} for name, indices in EXPOSURES.items()}


'''+s[i:]
s=s.replace('        limits = REGIME_LIMITS[r_idx]\n','')
s=s.replace('        # Record hard-check case and per-regime SLA case for each regime','        # Every block retains individual hard checks.')
i=s.index('        violations = {k: {"val": rm')
j=s.index('    # ---',i)
s=s[:i]+'''        print(spec.name, rm, r_hard_errs, flush=True)

    exposures = exposure_scores(regime_means)
    for (name, rm), limits in zip(exposures.items(), REGIME_LIMITS, strict=True):
        violations = {k: {"val": rm[k], "limit": limits[k]} for k in limits if rm[k] > limits[k]}
        record_case(
            name, f"{name}_regime_sla", not violations,
            {"means": rm, "limits": limits, "violations": violations},
        )
        print(name, rm, list(violations), flush=True)

'''+s[j:]
s=s.replace('"regimes": regime_means,','"regimes": exposures,\n        "blocks": regime_means,')
s=s.replace('5 acquisition regimes x 12 pairs','5 acquisition blocks x 12 pairs').replace('5 Regimes','5 blocks').replace('pooled_5_regime_bounds','pooled_5_block_bounds')
ast.parse(s)
v.write_text(s)
p=t/'environment/CONTRACT.md'
s=p.read_text()
i=s.index('Take arithmetic means')
j=s.index('The host also runs')
table=['| Scope | A (µm) | B (µm) | C | D | E (µm) | F (µm) |','|---|---:|---:|---:|---:|---:|---:|']
for name,row in zip(labels,caps):
 table.append('| '+name+' | '+' | '.join(map(str,row))+' |')
p.write_text(s[:i]+'''There are five blocks of 12 pairs each. Block 1 emphasizes local expansion, 2 chromatic drift and uneven staining, 3 axial anisotropy and slip, 4 mismatched optical blur and 5 combined stress. For each metric take the arithmetic mean within each block. The pooled score averages all five block means equally, counting each pair once.

Five overlapping acquisition regimes have independent limits. For each regime average the indicated block means equally. Low slip covers 1, 2 and 4. High slip covers 3 and 5. Strong channel attenuation covers 2 and 5. Mild channel attenuation covers 1, 3 and 4. High precision refers to lower bead localization noise and covers 1, 2 and 3. Each entry below is an inclusive upper bound on the corresponding unrounded mean. Hard checks apply separately to every pair.

'''+ '\n'.join(table)+'\n\n'+s[j:])
