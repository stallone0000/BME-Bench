from pathlib import Path
p=Path('environment/CONTRACT.md')
s=Path('../../easy-pool/bme-180-naturemachin-cardiac-health-assess__round-1/environment/CONTRACT.md').read_text()
s=s.replace('## Integration', '''Reconstruct clean, simultaneous electrical potentials under changing conduction, placement and perfusion. Transient repolarization changes belong in the output. Similar-looking disturbances at a moving electrode do not. The graded object is a single stream of twelve-lead waveforms. There are no event predictions or confidence outputs.

## Integration''')
i=s.index('With b=clip')
j=s.index('## Acquisition',i)
s=s[:i]+'''With b=clip((v−90)/12,0,1), the ordinary electrical component is B[c,j]=A F(pₙ,c,(1−b)eₙ+b hₙ,v) for c in [0,12). A is a common intrinsic ECG amplitude factor in [0.96,1.04] for the beat. The ordinary optical component is F(pₙ,12,eₙ,u−P).

### Transient physiology absent from calibration

Three spatial fields U, V, W are the 12 electrical values of calibration pattern 0, effort **index 4**, at samples 70, 144, 76 respectively. Each vector is divided by its own root mean square over the twelve leads. This normalization only defines the fields. The calibration does not contain labeled examples of the excursions below.

Define the unit-height Gaussian H(x,m,s)=exp(−0.5((x−m)/s)²) and smooth plateau L(x,l,r)=(1+tanh((x−l)/5))(1−tanh((x−r)/8))/4. Write J=L(v,91,128) and K=H(v,146,14). For signed beat loads a,d,w in mV, the simultaneous target in mV is

    Y[:,j] = B[:,j] + a U (J−0.75 K) + d V (J+0.75 K) + w W (J+0.4 K).

Every recording contains one run with nonzero a and another with nonzero d, in either order. These **active** runs last 6–10 beats each, 16 total. There is at least one **quiet** beat before, between and after the runs. Both loads vanish on quiet beats. Each run has its own randomly signed peak scale of magnitude 0.095–0.165, multiplied by a beat factor in [0.82,1.18]. A run can start or stop during loss of electrical telemetry. The background load w varies throughout, including quiet beats. These changes are separate from conduction pattern switches.

The reflected pulse varies with the episodes and with an independent vascular drift r. For x=u−P−τ the clean optical value in pulse units is

    F(pₙ,12,eₙ,u−P) + c₁ a H(x,137,10) + c₂ d H(x,155,10) + c₃ r H(x,146,10).

Here τ is a subject offset in [−3,3] samples and the three subject response coefficients are independently in [0.70,1.25] in the corresponding units. Neither vascular response nor drift is known. Background w and optical drift r follow the same stochastic law as the clock variables below, with (absolute bound, innovation SD) of (0.042,0.014) and (0.095,0.038) respectively. The pulse can be signed relative to its baseline.

Only Y is scored. The grader never shifts, scales, realigns, trims or imputes an output.

'''+s[j:]
s=s.replace('The PPG has a positive delayed pulse','The calibration PPG has a positive delayed pulse')
s=s.replace('Independent baseline wander', '''With probability 0.32 per beat a randomly selected electrical device channel also receives a contact offset C L(j,l,l+q) **after** mixing and gain. Here C is uniform in [−0.26,0.26] mV, l in [83,107] and q in [24,54] samples. This disturbance is independent of physiological episodes and has no corresponding change in the target.

Independent baseline wander''')
s=s.replace('For each of D,S,Q,P','For each of D,S,Q,P,w,r')
s=s.replace('For prediction X','For prediction X').replace('Each quantity below is multiplied by 1000 to give µV, or µV/sample for slope.','Write Z[j]=E[j]−M(E,4,14). Each quantity below is multiplied by 1000 to give µV.')
s=s.replace('| Slope | mean of abs(E[j+1]−E[j]) for j in [40,105) |\n','').replace('| ST | abs(M(E,102,116)−M(E,4,14)) |\n| T | abs(M(E,116,188)−M(E,4,14)) |','''| ActiveST | abs(M(Z,102,116)) on the 16 active beats |
| QuietST | abs(M(Z,102,116)) on the 16 quiet beats |
| Late | mean of abs(Z[j]) for j in [124,180) |''')
s=s.replace('all 32 beats per recording (only the 8 outage beats for Outage)', 'all 32 beats per recording unless restricted above (8 outage beats for Outage)').replace('| Wave | Slope | Excursion | ST | T | Outage |','| Wave | Excursion | ActiveST | QuietST | Late | Outage |')
s=s.replace('The single `python3 smoke.py`', 'The zero-calibration call must also satisfy the output tensor interface. The single `python3 smoke.py`')
p.write_text(s)
