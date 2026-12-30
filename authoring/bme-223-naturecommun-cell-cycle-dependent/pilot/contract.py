from pathlib import Path
p=Path('environment/CONTRACT.md')
s=p.read_text().replace('# Three-division lineage assay','# Three-division lineage assay with pooled marker counts')
s=s.replace('file size limit 64 MiB','file size limit 256 MiB').replace('There is no speed score.', 'The candidate build has a 120 second wall limit. There is no speed score.')
s=s.replace('The driver has already', '''* A count M followed by M records in `g.pools`. Each record contains nine integers `i0 x0 i1 x1 i2 x2 early slot0 slot1`. The three pairs are probes with interval index i and reference base x within that interval, on its specified homolog. The last three fields are exact pooled counts. Each pool covers three distinct paths. Each probe on a bridge lies on the original arm. A path can occur in two pools, with a distinct probe in each. No probe is reused.

The driver has already''')
s=s.replace('Each cycle the two copies fuse','In each cycle before healing the two copies fuse')
s=s.replace('At divisions 2 and 3, b = floor(L q_t / 100) using the **current** arm length and q2 or q3. A cut may fall on a junction, a previous fold or the proximal boundary.', '''At divisions 2 and 3 the nominal offset is r = floor(L q_t / 100) using the **current** arm length and q2 or q3. Among existing fold junctions j with |j−r| ≤ floor(L/4), rupture at the closest to r, breaking a tie toward the smaller offset. In the absence of such a junction use b = r. Cuts at ordinary junctions or at the proximal boundary are allowed.
* The initial arm has no fold junctions, even at inverted G1 joins. A fold junction is an internal gap indexed by the number of arm bases before it. On the short product the surviving folds are precisely the old j < b. On the long product all old j survive in R, each j > b also has a mirrored copy at 2L−j, and a new fold occurs at L if b < L. No other gaps count as folds. The new fold is ineligible for the rupture that creates it.
* Rupture at an existing fold heals the retained broken end **after** the usual short or long product is formed. Once healed, the derivative stays stable. At any remaining division each daughter inherits a copy of that entire derivative without fusion or rupture. The corresponding fair bit is still drawn and labelled. Healing changes no genomic coordinates or counts at the division of rupture. These rules define an idealized model.''')
s=s.replace('## Domain and verification','''## Exact marker assay and conservation

For each probe, count every occurrence of its original homolog and base in A_t, including any reversed or translocated copies. Let S_t be the sum of those counts for the three probes in a pool. The exact readout has no phase, background, normalization or noise.

    early       S_1
    slot[H]     2 S_1 − S_2
    slot[1−H]   S_3

The order H is the same across all pools and all noisy records in this call. Counts are observations of the same latent histories. The probe layout is fixed before any history is drawn.

The following conservation check applies to every call including boundary checks. For pool m let E_m, U_m, V_m denote the supplied early, slot 0 and slot 1 counts. Let s_mt be the sum over its probes of expected retained copy counts from the returned path rows, weighting each history by its reported probability. Define three vectors indexed by m

    x_m = V_m − U_m
    y_m = 2 s_m1 − s_m2 − U_m
    z_m = s_m3 − V_m

The implied common swap probability a is zero if all x_m are zero. Otherwise it is the value of Σ_m x_m (y_m − z_m) / (2 Σ_m x_m²) clipped to [0,1]. For each pool the absolute values of s_m1 − E_m, y_m − a x_m and z_m + a x_m must each be ≤ 1e−6. There is no additional output for this check.

## Domain and verification''')
s=s.replace('Each scored call includes','Each call includes').replace('and 1–200 windows.', '1–200 windows and 1–14 pools. Exact counts are integers from 0 to 6 for early and 0 to 24 for either late slot. Windows are nonempty and within their chromosome. Input reals are finite.')
s=s.replace('There are six panels of 2,000 independent calls each. Each panel is one fresh invocation with a 65 second wall limit.', 'There is one unscored boundary panel of 10 calls for execution, output validity and conservation. There are six scored panels of 9,000 independent calls each. Each panel is one fresh invocation with a 100 second wall limit.')
s=s.replace('The fifth loss is mean squared error on d(t,h) over', 'The fifth loss is mean squared error on the fraction d(t,h) / 2^t over')
s=s.replace('Targets are the realized noise-free means before phase, background or sample permutation.', 'Both predictions and realized noise-free targets are divided by 2^t before squaring their difference. No phase, background or sample permutation applies to these retained copies.')
s=s.replace('all ceilings, file, build, run, output and repeatability checks', 'all ceilings, conservation, file, build, run, output and repeatability checks')
s=s.replace('in copy units.', 'in the corresponding observation units.').replace('of \u0060g.windows[i]\u0060.\n\n* A count','of \u0060g.windows[i]\u0060.\n* A count')
p.write_text(s)
