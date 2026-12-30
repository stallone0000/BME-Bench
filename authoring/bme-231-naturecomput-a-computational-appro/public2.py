from pathlib import Path
a=Path(__file__).resolve().parent
d=a.parents[1]/'tasks'/a.name
old=a.parents[1]/'easy-pool'/(a.name+'__round-1')
p=(old/'environment/CONTRACT.md').read_text().replace('# Conditioned cortical response','# Cortical perturbation under finite receptor modulation')
p=p.replace('384 independent virtual subjects, four regimes of 96','512 independent virtual subjects, four regimes of 128').replace('K = 6','K = 9').replace('N is even','N is divisible by four')
p=p.replace('| initial |','| dose | B,R | nonnegative ligand additions, row sum at most one |\n| initial |')
p=p.replace('Return theta of shape','''### Anatomical and acquisition coordinates

The preparation uses four-site bundles. Each consecutive block of four anatomical regions has identical initial, drive, use and recovery within that subject. All other settings can vary. The recording head has four source ports per bundle. Their correspondence to those four regions is unrecorded. For each subject and bundle independently, a uniform random permutation π maps **port to region** within that block, fixed across all epochs and independent of the fields, settings and noise. Every site occurs once. There is no port mapping between bundles.

The arrays sensor, color, leak and obs use **detector order**, with the detector numbered like its primary port. All other regional axes, including both axes of each tract matrix, the rows of basis and both returned arrays, use **anatomical order**. No correspondence array is requested or scored. Reconnection uses anatomical coordinates throughout.

Return theta of shape''')
p=p.replace('excitatory decay time (ms), inhibitory decay time','excitatory decay time (ms), unmodulated inhibitory decay time')
p=p.replace('Conditioning has no tracts','Conditioning has no axonal tracts').replace('There are no intervening steps.', '''There are no intervening steps.

### Finite ligand bath

A well-mixed bath couples all N regions of one subject even during conditioning. Regional receptor populations have equal capacity. Each region has reversibly bound fraction H and irreversibly trapped fraction T. The vacant fraction is 1−H−T. C is the amount of free ligand divided by total site capacity, one scalar per subject. Start with C = H = T = 0. At the start of **every** epoch including zero add that epoch’s dose to C before the first step. No other boluses, washout or resets occur. At reconnection copy all inventories into each arm. The two baths thereafter evolve separately.

At every tick compute the following simultaneous changes. I is the pre-step inhibitory rate in Hz. The factor 0.009 has units of seconds. The mean is over the N regions of that subject and arm, with equal weights.

```
capture_n = C (1 − H_n − T_n) (1 − exp(−0.009 I_n))
detach_n  = 0.016 H_n
lock_n    = 0.009 H_n
C'        = C + mean(detach − capture)
H'_n      = H_n + capture_n − detach_n − lock_n
T'_n      = T_n + lock_n
```

The three site fractions are nonnegative and sum to one. T cannot decrease. Free ligand is nonnegative and C + mean(H + T) equals cumulative dose. In the local step below regional_parameters equals the corresponding theta row with **1.15 (H + T) ms added to its inhibitory decay time** using pre-step occupancy. This effective decay time need not lie within the unmodulated bounds. All other entries are unchanged. No ligand term is added to the drive. Pool conservation is part of the forward model. The reference checks its own pool balances and nonnegativity to 1e-12. The submitted trajectory is checked by componentwise reconstruction as specified below.

### Local and resource updates''')
p=p.replace('Adjacent index pairs (0,1), (2,3), … share sensitivity footprints. Write p for n\'s partner, f for detector n\'s leak at that frame. The two readings at detector n equal','Adjacent **port** pairs (0,1), (2,3), … share sensitivity footprints. Write p for the partner of port a, f for detector a’s leak at that frame. The two readings at detector a equal')
p=p.replace('sensor_n ((1−f) s_n + f s_p) + color_n error_n','sensor_a ((1−f) s_{π(a)} + f s_{π(p)}) + color_a error_a')
p=p.replace('and short or long delays','zero dose, a full bolus in the last epoch and short or long delays')
p=p.replace('Use only the two submitted files','The solver session allows 3600 seconds. Container storage is 8192 MiB. Use only the two submitted files')
(d/'environment/CONTRACT.md').write_text(p)
(d/'instruction.md').write_text('''Estimate regional excitatory and inhibitory decay times, spike adaptation and tonic input in a virtual cortex. Four-site recording bundles have lost their anatomical registration. Detector footprints overlap and change during calibration. A limited supply of receptor modulator redistributes as the columns fire, and some remains trapped. Predict sham and repeated focal stimulation responses on the reconnected tract network from the same conditioned tissue.

'''+(old/'instruction.md').read_text().split('\n\n')[1].strip()+'\n')
