from pathlib import Path
p=Path('environment/CONTRACT.md')
s=p.read_text()
s=s.replace('The worker, both calibration files and smoke script are fixed.', 'Leave all other workspace files unchanged, including this contract, the worker, both calibration files and smoke script. No sitecustomize.py, usercustomize.py or .pth hooks.')
s=s.replace('Each planning worker has 45 seconds. The smoke test, read-only input check and small physics checks each have 30 seconds. Each calibration probe has 25 seconds.', 'Each planning worker and the scaled optimizer probe have 60 seconds each. The 3072 MiB limit applies to peak planning worker RSS. The smoke test, read-only input check and small physics checks each have 30 seconds. Each transport calibration probe has 25 seconds. The worker uses single-threaded BLAS.')
s=s.replace('The simulator must respond to changes in the supplied integral dose and stopping power tables.', 'The simulator must use the instance’s generate_beam for dose and respond to changes in the supplied tables. Separate calibration probes multiply lookup_ID by 1.37 or HU_to_RSP[:,1] by 1.04. The same unit-column tolerance applies.')
s=s.replace('the mean target dose across all scenarios and target sites must lie in [9, 11] Gy.', 'the final mean target dose across all scenarios and target sites must lie in [9, 11] Gy. The slot and quantized weight requirements still apply.')
s=s.replace('There are no future observations or adaptation between deliveries.', 'The input specifies alternative feedback histories. Only the reported history can affect a delivered decision. No access to the realized scenario index is available to the controller.')
s=s.replace('Sizes are positive, N ≤ 100, G ≤ 6, R ≤ 8, S ≤ 6, L between 2 and 256, V ≤ 500, K = N G R ≤ 2500.', '''| stage | N | Pass index, 0, 1 or 2 |
| live | S × N | Integer incidence, 1 if the slot executes on that path and 0 otherwise |
| origin | N | Start of the local clock in absolute ms |
| loss | N × R | Positive range-shifter heat deposited per unit weight, in normalized heat units |

All input entries are finite. Voxels, labels, stages and incidence entries are integers. Sizes are positive, N ≤ 160, G ≤ 6, R ≤ 8, S ≤ 6, L between 2 and 256, V ≤ 500, K = N G R ≤ 4200.''').replace('clock samples |\n\n| stage','clock samples |\n| stage')
s=s[:s.index('## Reservations')] + '''## Respiratory feedback and reservations

The three passes rescan the target. At each pass the distinct sets of scenarios with live[:,i] equal to one partition the scenario ensemble. Pass 0 has a single set. Each subsequent partition refines the previous one. The current set is the feedback available before that pass. Slots for the same observation occur just once in the input and take one common decision for all paths through them. No independent adjustment for a hidden scenario, splitting across alternatives, transferring fluence between sibling branches or additional pulses is permitted. All acceptance paths have all three passes. Small interface and physics probes may consist of pass 0 alone. Only acceptance cases have performance limits.

On path s, execute exactly the rows i with live[s,i] = 1 in increasing i order. Pass indices are nondecreasing along each path. Clock origins are nonnegative and successive origins on that path differ by at least clock[-1]. Mutually exclusive branches may overlap in absolute time. Couch travel, settling and initial range reset are included in the reservations. Local trigger and switching times are independent of previous choices. Dose and heat persist across passes.

''' +s[s.index('For slot i, gate'):]
s=s.replace('Each `w[i]` is in [0,2.5] and represents integrated fluence, with no additional duration factor. Return a single schedule and weight vector for the entire ensemble.', '''Each `w[i]` is integrated fluence, with no additional duration factor. It must equal q/8 for an integer q from 0 through 20. A zero pulse still requires a valid id. Return one length-N schedule and weight vector for the entire tree. The Point time is local and excludes origin.

### Range-shifter heat

Use the lumped pulse model. On each path initialize heat H and previous absolute time u to zero. At every executed slot with selected range index r and local Point time t, the absolute pulse end is e = origin[i] + t + dwell[i]. Update

    H = H exp(−(e − u) / 28000) + loss[i,r] w[i]
    u = e

The time constant is in ms. Cooling is continuous between deposits. Deposit the entire load at pulse end. There is no heat reset, sharing between mutually exclusive slots, clipping, extra waiting or change in the unit dose kernel due to heat. The peak interlock applies after every update, including the last pulse.''')
s=s.replace('Total dose in each scenario is the sum of selected unit columns scaled by their respective weights.', '''The unit column calculation ignores live. Even counterfactual scenario-slot pairs have supplied traces and require full physical columns. The cumulative dose after pass p at site v in scenario s is

    C[p,s,v] = sum over i with stage[i] ≤ p of live[s,i] w[i] beams[s,ids[i],v].

Each update adds dose irreversibly in the same material frame. The worker reports C[2].''')
s=s[:s.index('## Binary acceptance')] + '''## Binary acceptance

Every check must pass. There are six regimes with two acceptance phantoms each. All dose statistics and heat histories are computed by independent binary64 replay of the submitted decisions. RMS means square root of the arithmetic mean of squared entries over all indicated indices, including zero entries. T is final target dose C[2] restricted to label 0. B is final distal dose C[2] restricted to label 1. Both include every scenario. For each statistic the pooled ceiling applies to the arithmetic mean of the twelve case values. In each regime the worst of its two case values must also meet the regime ceiling. Equality passes.

| Statistic | Case value | Pooled ceiling | Regime maximum |
| --- | --- | ---: | ---: |
| Target (Gy) | RMS of T − 10 | 0.560 | 0.575 |
| Motion (Gy) | RMS of T minus its per-site mean over all scenarios | 0.125 | 0.131 |
| Distal (Gy) | RMS of B | 5.78 | 5.95 |
| Interim (Gy) | RMS of C[p,s,v] − 10(p+1)/3 jointly over p in {0,1}, all scenarios and target sites | 0.520 | 0.550 |
| Heat | Maximum H over all paths and all executed pulse ends | 3.31 | 3.41 |

The following safety limits apply to the final dose of **every scenario of every case**.

* No target voxel may exceed 13.8 Gy. No entrance voxel may exceed 12.9 Gy. No distal voxel may exceed 10.4 Gy.
* D95 must be at least 7.5 Gy. For M target sites this is the value at zero-based index floor(0.95 M) in descending dose order, without interpolation. Equal doses are interchangeable.
* V95 must be at least 65 percent. This is 100 times the fraction of target sites receiving at least 9.5 Gy, including equality.

The fixed report fields are V95 in percent, D95 in Gy, maximum target dose as a percent of 10 Gy and maximum over both non-target labels in Gy. These limits apply only to this simulation. The tiny smoke case checks the interface only.
'''
p.write_text(s)
