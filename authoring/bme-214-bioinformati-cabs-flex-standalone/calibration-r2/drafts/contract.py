from pathlib import Path
import sys
a=Path(__file__).parent
p=Path('environment/CONTRACT.md')
s=(a.parents[1]/'easy-pool'/(a.name+'__round-1')/p).read_text()
s='''# Shared conformer archive for pulse labeling and fractionation

Store a single population-weighted panel of observed conformations for two passes of a downstream separation. Frames index possible structures. A molecule can change conformation between collections while retaining its label. All steps are known when the panel is made. The separation order is independent of the frame indices.

''' + s[s.index('## Submission boundary'):]
s=s.replace('There are two CPU cores','The live execution check requires weighted fitting through superimpose_to and kabsch, distance and contact construction through mk_dmtx and mk_cmtx on every frame, then representatives, reduce, fractions and profiles. Imports and these calls must be silent on stdout. There are two CPU cores')
s=s.replace('at step s','for untagged capture at step s')
s=s[:s.index('## Serial')] + (a/'protocol.md').read_text()+s[s.index('## Structural profiles'):]
s=s.replace('Y for the corresponding','X for the corresponding').replace('Y[f,i]','X[f,i]').replace('Y[f,j]','X[f,j]')
s=s.replace('M, A, D, H and L concatenated','M, A, D, H, L and Y concatenated').replace('including L,','including L of length 2S and Y of length 2S+1,')
s=s.replace('## Quantitative acceptance','''In direct calls each A entry must be at least −1e−12. For each row the maximum absolute entry of D−Dᵀ must be at most 1e−9 and the smallest eigenvalue of (D+Dᵀ)/2 at least −1e−8. Require A[i]²−D[i,i] ≤ 1e−9. For any site identical across frames require |A[i]| and all |D[i,j]| ≤ 1e−10. For a common proper rigid motion of all frames, M follows that motion and A and D are invariant, to maximum absolute error 1e−7. Inputs and outputs are real. The driver and verifier use float64 arithmetic.

## Quantitative acceptance''')
s=s.replace('M,A,D,H,L','M,A,D,H,L,Y').replace('    activity       ΔL[l]²','    process        mean_{l=0,...,2S−1} ΔL[l]² + 16 mean_{l=0,...,2S} ΔY[l]²')
s=s[:s.index('For each trajectory average')] + '''Average the first four squared errors separately over all 4S+2 conditional rows with equal weight, regardless of yield. The process error above already covers one trajectory. Each of four hidden regimes contains 128 trajectories. They vary in backbone geometry, collective motion, confidence, population skew, affinity selectivity, contact cutoff and compression budget. For each axis the regime score is the square root of the arithmetic mean of trajectory errors. The pooled score is the square root of the mean of the four squared regime scores. Both the pooled limit and the per-regime limit for every regime apply independently. Interface and direct profile checks do not contribute to these scores.

| Error | Pooled maximum | Maximum for every regime |
| --- | ---: | ---: |
''' + ''.join(f'| {ax.title()} | {x} | {y} |\n' for ax,x,y in zip(['position','excursion','covariance','contact','process'],sys.argv[1:6],sys.argv[6:])) + '\n'+ s[s.index('All numerical limits'):]
p.write_text(s)
