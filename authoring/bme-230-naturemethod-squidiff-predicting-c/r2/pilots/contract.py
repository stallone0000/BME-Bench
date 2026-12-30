from pathlib import Path
p=Path('environment/CONTRACT.md')
s=Path('../../easy-pool/'+Path.cwd().name+'__round-1/environment/CONTRACT.md').read_text()
s=s.replace('Longitudinal pooled transcript panels','Serial perfusion and split-reader transcript panels').replace('Each well contains three labeled lineages.', 'Each well is a recirculating loop with three chambers, one per labeled lineage. The return flow from the previous visit reaches the first chamber before the current draw propagates downstream. At a single service break a common balance records total uptake and a second pulse cartridge takes over. Neither lineage nor fluid state resets.').replace('The verifier compares','Keep all other workspace files unchanged. The verifier compares')
s=s.replace('Panel, y, meter, pulse and window','Panel, y, meter, pulse, window, cut and balance')
s=s.replace('Base probabilities indexed','Base weights indexed').replace('| switch |','''| order | T,3 | Permutation of chamber indices in flow order at each visit (int64) |
| flow | T,3,22,22,22 | Positive response factors by visit, receiving chamber, upstream state, old local state and new local state |
| switch |''')
s=s.replace('and window, cut','and window, cut').replace('The rest are float64.', 'Order is also int64. The rest are float64.')
s=s.replace('1 during a single contiguous handover interval, 0 otherwise','1 when cartridge registration is uncertain, 0 on registered visits (any pattern)').replace('Nonnegative relative weights by physical well and reader row, at most four positive entries per physical well |','''First cartridge weights by physical well and reader row |
| reset | N,N | Second cartridge weights in the same convention |
| cut | 1 | Last visit of the first cartridge, 0 ≤ cut[0] < T |
| balance | 1 | Exact sum over all wells of cumulative units spent through cut[0] |
| seal | N,N,R | Probability in (0,1] of a positive continuity assay by first row, second row and spend through cut[0] |''')
s=s.replace('The tables specify','Both cartridge weight matrices are nonnegative, each with at most four positive entries per row and at least one positive bijection product. The tables specify')
s=s.replace('For a possible new triple d define','''Write (i,k,l) = order[t]. For a possible new triple d the upstream states are

    u_i = s_l,   u_k = d_i,   u_l = d_k.

The inlet samples the previous state of the chamber last in **today’s** flow order even on a reversal. Downstream chambers sense the current upstream state. Define''')
s=s.replace('∏_c step[t,c,s_c,d_c].','∏_c (step[t,c,s_c,d_c] flow[t,c,u_c,s_c,d_c]).').replace('The denominator ranges','There is no separate normalization of any chamber after applying flow. The denominator ranges')
s=s[:s.index('One bijection')] + '''Let C = cut[0]. Two independent bijections π and ρ from physical wells to reader rows are drawn independently of the paths before observing any data. Their joint prior is proportional to

    ∏_n routing[n,π(n)] reset[n,ρ(n)].

When window[t] = 1 the pulse of well n is stored at row π(n) for t ≤ C and row ρ(n) for t > C. With window[t] = 0 it is stored at row n. The cartridge assignments still apply to the continuity assay even with no uncertain pulse visits. The two colors always travel together. All other observations use physical well coordinates unless specified otherwise.

Let D_n be the updated cumulative spend at C. A separate optical assay checks the residual volume marker across the cartridge change. Given paths and assignments, each well independently yields a positive check with probability seal[π(n),ρ(n),D_n], independent of both count detectors. **All checks were positive**. Condition on those events and the exact balance observation Σ_n D_n = balance[0], in addition to the count records and individual meters. These observations apply even if C = T−1, when the second cartridge supplies only the continuity measurement.

''' + s[s.index('The target for cell'):]
s=s.replace('in the assignment','in both assignments').replace('the unknown bijection','both unknown bijections and all continuity and balance observations')
s=s.replace('* Repeated identical','* The absolute difference between balance[0] and Σ_{n,u≤C,c,p} cell[n,u,c,p,1] must be at most 0.00001.\n* Repeated identical')
s=s.replace('The verifier includes unscored interface and boundary batches, an identical-input replay and a direct resolve input immutability check.', 'The verifier uses three unscored boundary batches, six scored plates, one identical-input replay of a scored plate and one direct resolve call on an unscored plate for input immutability. The wall clock includes all of these calls.').replace('within 0.0002 absolute error','within 0.0002 absolute error').replace('finite in [0,1].','finite in [0,1] with 10⁻¹² absolute tolerance on the endpoints.')
s=s.replace('1.30','1.24').replace('1.24 | 1.24','1.20 | 1.24')
s=s.replace('Only the pulse reader has uncertain registration.', 'Pulse rows and their continuity measurements have uncertain registration.')
p.write_text(s)
