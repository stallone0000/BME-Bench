from pathlib import Path
a=Path(__file__).resolve().parent
p=a.parents[1]/'tasks'/a.name/'environment/CONTRACT.md'
s=(a.parents[1]/'easy-pool'/(a.name+'__round-1')/'environment/CONTRACT.md').read_text()
s=s.replace('No command-line submission is needed.', 'Do not shadow any frozen method or redefine the class. No command-line submission is needed.')
s=s.replace('600 seconds for the entire verification.', '600 seconds for the entire verification including process startup and shutdown. The verifier reserves five seconds for cleanup and limits the Python run to 595 seconds. Its submission worker must exit cleanly within five seconds after the last call.')
s=s.replace('There are ten','There are six').replace('Pairs are independent.', 'Pair-specific unknowns are independent across pairs given the design.')
s=s.replace('No later data are available until return.', 'A separate worker receives this prefix only. No later data are available until return.')
s=s.replace('M from 4 through 20','M = 5T').replace('Probes carry no statistical error limits.', 'Probes carry no statistical error limits. They may use fewer bridges and fewer reference positions. The verifier can also replay arbitrary probe edits in [−0.15,0.15]. The smoke example uses placeholder values only.')
s=s.replace('| exchange |', '''| uptake | (M,) | Surface capture coefficient, in concentration ratio units. |
| elute | (M,) | Fraction of previously bound material released. |
| exchange |''')
s=s.replace('Rows already released are unchanged.', '''Patient data through mix are indexed by source patient. Channel is shared. Retain through log_reading describe the physical port with the same index, regardless of inlet routing. All fields keep the same leading dimension. Rows already released are unchanged.''')
s=s[:s.index('Let i denote')] + '''### Inlet valve and chamber memory

Within a pair let p be the other index relative to i. Assay row m is a processing index continuing across releases. The two samples at row m have the same lab c = channel[i,m]. Patient i supplies a pooled ratio F. The inlet valve has one unobserved binary setting per pair per visit, constant for its five consecutive rows. These settings are independent fair draws, independent of the edits, bridges and analytical noise. For t = floor(m/5), let src(i,t) equal i in the straight position and p in the crossed position. Both lanes of the pair cross together. The measured rows stay in physical port order. Valve settings are latent and require no separate return value.

Each port and lab has a unit-volume chamber with mobile concentration H and surface inventory W, both in normalized amount per chamber volume. Surface capacity is 0.45. Initially H = 1 and W = 0.225 everywhere. For each row compute the following on both ports, using old values on all right-hand sides except where a new quantity is explicitly named.

```
F[i,m] = sum_j mix[i,m,j] * Y[i,j,c]
V[i] = retain[i,m] * H[i,c] + (1 - retain[i,m]) * F[src(i,t),m]
capture[i] = uptake[i,m] * (1 - W[i,c]/0.45) * V[i] / (1 + V[i])
release[i] = elute[i,m] * W[i,c]
W_new[i,c] = W[i,c] + capture[i] - release[i]
H_new[i,c] = V[i] - capture[i] + release[i]
R[i,m] = (1 - exchange[i,m]) * H_new[i,c] + exchange[i,m] * H_new[p,c]
L[i,m] = log(R[i,m])
```

The equal-volume outlet split occurs after surface transfer. The sum of R + W_new across a pair equals the sum of V + W for that row. Mobile ratios remain positive and 0 ≤ W ≤ 0.45. The simulator checks the paired sum to absolute tolerance 1e−12. Store H_new and W_new only for lab c. Exchange does not alter stored states. Chambers stay with their physical port through valve changes, time gaps and release boundaries. No other storage, decay or reset applies.

### Electronics

''' + s[s.index('A pair shares'):]
s=s.replace('All designs and standard deviations needed to interpret a reading are supplied.', 'The valve setting, calibration states, patient edits and realized noise are hidden. All design coefficients and standard deviations are supplied.')
s=s.replace('Analytical noise scales','Uptake ranges from 0.07 to 0.39 and elution from 0.10 to 0.64. Their ranges can shift abruptly at a release. Analytical noise scales')
s=s.replace('0.022','0.030').replace('1.3 times nominal','1.3 times the smaller of nominal and 0.022')
s=s.replace('finite NumPy float64 arrays','finite NumPy float64 arrays').replace('A failed hard check','Use exact Python tuple and NumPy ndarray types. A failed hard check')
s=s.replace('indicated channel or assay','indicated channel or bridge coordinate')
s=s[:s.index('Calibration uses D')] + '''For the bridge error, repeat the true S along both rows of each patient pair before subtraction. Each bridge coordinate is scored once per patient at its original commitment.

| Error array | Pooled maximum | Standard maximum | Elevated retention maximum | High exchange maximum |
|---|---:|---:|---:|---:|
| First differences of v−U across visits, later minus earlier, all three channels | 0.0290 | 0.0291 | 0.0299 | 0.0307 |
| log(P/Y) on channels 0–2 | 0.0199 | 0.0200 | 0.0205 | 0.0213 |
| log(P/Y) on channels 3–7 | 0.00159 | 0.00157 | 0.00165 | 0.00172 |
| log(P/Q) − log(Y/A) | 0.00918 | 0.00925 | 0.00945 | 0.00965 |
| s − S, all coordinates | 0.316 | 0.321 | 0.321 | 0.321 |

Use the high exchange column if any exchange exceeds 0.23. Otherwise use elevated retention if any retain exceeds 0.30. All other cohorts are standard. Every cohort must meet its own five ceilings regardless of the performance of other cohorts in its class.

Each pooled score is the root mean square of the six cohort scores for that metric. Limits are inclusive without rounding. Reward is 1.0 exactly when all hard checks, all five pooled inequalities and all thirty individual cohort inequalities hold. Otherwise reward is 0.0. Evaluation may stop early after a hard failure or a score over five times its cohort limit.
'''
p.write_text(s)
