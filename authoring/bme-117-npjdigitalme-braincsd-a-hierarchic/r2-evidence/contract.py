p='environment/CONTRACT.md'
s=open(p).read()
s=s.replace('G=5 slice packets, Q=9', 'G=5 slice packets, R=5 vascular territories, Q=9')
s=s.replace("| scan['span']", """| scan['mate'] | V | Paired parcel index, a fixed-point-free involution |
| scan['link'] | B,V | Signed coupling coefficient, absolute value below 1, opposite values on paired parcels |
| scan['region'] | V | Vascular territory ID from 0 through R−1 per source |
| scan['persist'] | scalar | Vascular tone persistence in (0,1) |
| scan['response'] | V | Signed background susceptibility response in percentage points per unit tone |
| scan['diversion'], scan['swing'] | scalar each | Mean and modulation of the diverted fraction, with 0 < swing < diversion and diversion + swing < 1 |
| scan['storage'] | scalar | Fraction of reservoir content retained per frame in (0,1) |
| scan['drain'] | V | Downstream destination of each source, a permutation |
| scan['saturation'] | V | Positive signal loss coefficient per squared unit of packet history |
| scan['span']""")
s=s.replace('With the preceding event vector initially zero, the event amplitude is','''Each block also draws one independent hidden orientation o[b] uniformly from {−1,1}. Let m(v) = mate[v] and c = o[b] link[b,v]. The paired response mixes the two simultaneous innovations, conserving their combined squared amplitude. The preceding event vector is initially zero. The innovation, coupled recruitment, event amplitude and clean series are''')
s=s.replace('    z[l,v] = h z[l−1,v] + sqrt(1−h²) e[l,v]', '''    C[l,v] = sqrt(1−c²) e[l,v] + c e[l,m(v)]
    z[l,v] = h z[l−1,v] + sqrt(1−h²) C[l,v]''')
s=s.replace('library and ordered pair schedule','library, pairing, link, orientations and ordered pair schedule')
s=s.replace('2. Each packet', '''2. Each vascular territory k has an unobserved dimensionless tone P[t,k]. Set P[−1,k] = 0 and start each source reservoir S[−1,v] at zero. For independent standard normal draws ε[t,k], the dynamics with b = persist, ρ = storage, p = P[t,region[v]] and u the unique upstream parcel satisfying drain[u] = v are

       P[t,k] = b P[t−1,k] + sqrt(1−b²) ε[t,k]
       α[t,v] = diversion + swing tanh(p)
       S[t,v] = ρ S[t−1,v] + α[t,v] F[t,v]
       D[t,v] = (1−α[t,v]) F[t,v] + (1−ρ) S[t−1,u]
       H[t,v] = D[t,v] + response[v] p

   This is a discrete transport model for signed contrast in the phantom. Freshly diverted contrast can first emerge on the next frame. Sum over parcels of D[t] + S[t] equals the sum of F[t] + S[t−1]. The simulator checks absolute discrepancy strictly below 1e−10 per frame. The background response lies outside this balance. Unreleased contrast stays in storage at the end. No extra frames are appended.

3. Each packet''')
s=s.replace('State updates include every frame','Both vascular and packet state updates include every frame')
s=s.replace('3. For observed row','4. For observed row').replace('       Y[t,v] = sum_i w[i] F[t,index[t,v,i]] + sensitivity[v] r[t,g]\n                + sum_j', '''       A[t,v] = exp(−saturation[v] r[t,g]²)
       Y[t,v] = A[t,v] sum_i w[i] H[t,index[t,v,i]]
                + sensitivity[v] r[t,g] + sum_j''')
s=s.replace('4. The fixed scanner converts the three log echoes to Y by temporal echo calibration, polarity-specific navigator subtraction and network gain correction.', '''5. For echo i with relative time te[t,i], the log echo is a common intercept per sample plus te[t,i] times (gain[n(v)] Y[t,v] + polarity[t] navigator[t,v]). The fixed scanner obtains the slope across the three echoes with an intercept, subtracts the signed navigator and divides by the network gain.''')
s=s.replace('and spin retention center. Only combinations from a fixed twelve-row design are tested. Both independent runs', ''', spin retention center, storage, tone persistence, diversion, swing and saturation scale. Only combinations from a fixed six-row design are tested. All five independent scans''').replace('scale ,','scale,')
s=s.replace('Network membership and balanced packet assignments are shuffled independently.', '''Network membership, balanced territory assignments and balanced packet assignments are shuffled independently. Pairing and drainage are independent of these labels. Paired links vary by block, while the same drain permutation applies throughout.''')
s=s.replace('a contiguous outage for each network','four contiguous outages of 4 to 6 frames each per network')
s=s.replace('Let D be subject output','In this section let D be subject output').replace('4 × 6 × 6 entries of Aᵀ (D[j+1] − D[j]) A for j from 1 through 4, including diagonal network pairs','4 × V × 6 entries of (D[j+1] − D[j]) A for j from 1 through 4, including each parcel’s own network')
s=s.replace('Each of 12 hidden acquisition regimes contains two scans. For every axis take the RMS of the two scan errors for each regime. The pooled error is the RMS of the 12 regime errors. All six pooled limits and all 72 regime limits','''Each of six hidden acquisition regimes contains five scans. For every axis take the RMS of the five scan errors for each regime. The pooled error is the RMS of the six regime errors. All six pooled limits and all 36 regime limits''')
s=s.replace('Regime labels below identify score rows only and are unavailable to the model.', '''The model receives no regime label. The verifier can fail early after one scan from every regime if even assigning zero error to every remaining scan would exceed any limit. Otherwise it scores all 30 scans and then replays the first scan once for the equality check only.''')
s=s[:s.index('| R01')]+'LIMITS\n\n'+s[s.index('The score is binary.'):]
s=s.replace('3 GiB total','1.75 GiB total').replace('3,221,225,472','1,879,048,192').replace('570 seconds','840 seconds').replace('600-second','900-second')
s=s.replace('The miniature call has smaller dimensions.', 'The miniature call has smaller dimensions and arbitrary synthetic input for interface checks only.')
open(p,'w').write(s)
