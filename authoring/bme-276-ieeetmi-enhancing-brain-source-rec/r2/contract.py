from pathlib import Path
p=Path('environment/CONTRACT.md')
s=(Path('../../easy-pool')/(Path.cwd().name+'__round-1')/p).read_text()
s=s.replace('# Switched-acquisition EEG current imaging','# Evoked EEG imaging in the presence of intermittent neural activity')
s=s.replace('Both editable method bodies must change.', '''Use regular UTF-8 Python files. Keep the original classes and signatures and change both method bodies. Empty bodies, pass, ellipsis, a bare return and direct returns of input arguments are invalid. Do not redefine existing operators or classes. Keep the geometry, fields and noise calibration unchanged.''').replace(' A bare return of the starter argument still counts as unchanged.', '')
s=s.replace('Passing through the unchanged inverse tensor or returning only unchanged volume and/or noise entries in a tuple, list or dictionary is invalid.', 'Returning unchanged volume or noise, even as copies, or a tuple, list or dictionary containing only such entries or no entries is invalid.')
s=s.replace('Use deterministic CPU computations','Use deterministic CPU computations')
s=s.replace('Each snapshot has one extended generator.', '''Each session consists of 20 consecutive, non-overlapping stimulation trains of 32 events. Event t belongs to train floor(t/32). One target generator is present at every event. A second, non-target neural generator is intermittent. Both act before amplification and see the same lead field.

The target is an extended generator.''')
s=s.replace('Each centre occurs once or twice in random order, with all sites represented.', 'Each site is a target centre once, plus one extra occurrence for each member of a uniformly chosen subset of B−N distinct sites. Shuffle all B occurrences together.')
s=s.replace('The fixed inverse receives the following measurement in nV.', '''All electrode standard deviations in this contract use population normalization. Both the injected background strength and noise calibration are relative to the target-only s.

Each train has its own fixed background centre, width and signed unit direction. Choose the 20 centres uniformly without replacement from all sites, independently of the target sequence. Draw independent uniform directions on the sphere and shuffled stratified uniform widths in [12,26] mm over trains. Form a map Z by the same Gaussian formula with norm 1 nA·m. Within that train define H = LZ / std(LZ), without subtracting a mean from the numerator. H can overlap the target field. For each train choose 20 burst positions uniformly without replacement. There β has independent equiprobable signs and magnitudes drawn as shuffled stratified uniform samples in [1.1,1.9] within that train. The other 12 positions are quiet with β = 0. Quiet refers only to this background. The background contribution s β H must be excluded from the reconstruction. Neither the burst labels nor the background maps are supplied.

The fixed inverse receives the following measurement in nV.''')
s=s.replace('V[m] + s R u','V[m] + s β H[m] + s R u')
s=s.replace('an independent standard normal vector','an independent standard normal vector')
s=s.replace('The independent noise calibration is s times a stratified uniform event fraction','The independent noise calibration is s times a shuffled stratified uniform event fraction')
s=s.replace('There are four acquisition regimes', 'Retained electrodes are a uniformly selected subset of a 61-electrode array in original relative order. There are four acquisition regimes')
s=s.replace('2. **Direction**'+s.split('2. **Direction**')[1].split('\n')[0], '2. **Quiet** is ‖L(Y − X)‖₂ / ‖LX‖₂ across retained electrodes, averaged only on the 240 events with β = 0. This measures loss of clean evoked signal when the background is absent.')
s=s.replace('5. **Field** is ‖L(Y − X)‖₂ / ‖LX‖₂ across retained electrodes, using the true clean field before gain or noise.', '5. **Burst** is ‖L(Y − X)‖₂ / ‖LX‖₂ averaged only on the 400 events with β ≠ 0. Both field errors use the true evoked signal before amplification, background activity, interference or noise.')
s=s.replace('Average events equally within a session','For each metric average its eligible events equally within a session (all 640 for Current, Transport and Peak)').replace('| Direction |','| Quiet |').replace('| Field |','| Burst |')
p.write_text(s)
