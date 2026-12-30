from pathlib import Path
p=Path('environment/CONTRACT.md')
s=Path('../../authoring/'+Path.cwd().name+'/r1-archive/task/environment/CONTRACT.md').read_text()
s=s.replace('# Rolling donor panel','# Split-library donor panel').replace('No identifier,','No donor identifier,')
s=s.replace('Rows are distinct droplets with no order semantics or cross-panel matching.', 'There is no cross-panel droplet matching. Discovery has one row per droplet in random order. Readout rows follow the partial barcode layout below.')
s=s.replace('in each readout lane.', 'in each readout lane. M is divisible by 10.')
s=s.replace('Coverage varies by droplet, locus, expression module, panel block and lane, independently of donor, allelic state and doublet status.', 'Conditional on the retained targets, coverage varies by row, locus, expression module, panel block and lane, independently of current assignments and expression states. Each row has its own coverage draw.')
s=s.replace('Each readout droplet','Each scored readout row')
s=s.replace('The state is fixed across both blocks and all loci of that cell.', 'The state is fixed across both libraries, both blocks and all loci of that cell.')
s=s.replace(' Readout has round(M × prior) doublets on each lane, using Python rounding in both captures.', '''

Each readout lane has M/2 droplets, each split across two complementary RNA enrichment libraries. Exactly round((M/2) × prior) droplets are doublets. Use Python rounding in both captures.''')
s=s.replace('Either member of a pair is equally likely to supply the smaller share `minor`. The other supplies `1-minor`. Shares do not change across loci.', '''In library 1 a fair coin independently selects which of the two cells contributes fraction `minor`. The other supplies `1-minor`. In library 2 their shares are reversed. This models enrichment of different components of heterotypic doublets in two fractions. Shares are constant across loci within a library. Singlets contribute the same cell to both libraries.''')
s=s.replace("For a given droplet and locus",'''The physical droplets are shuffled and partitioned into groups of five sharing a partial barcode. In each consecutive group of ten rows, offsets 0–4 are those five droplets in library 1 and offsets 5–9 are the same five in library 2 in an independent uniform permutation. No full barcode is available. Different droplets in a group may have identical donor assignments. The true event of a row is the singlet donor or unordered donor pair of its physical droplet. Score and transfer both libraries in the supplied row order.

For a given row and locus''')
s=s.replace('across loci and droplets','across loci and rows')
s=s.replace('After each commit, `bridge.transfer` retains only singlet evidence from the outgoing right block.', '''The entire right block of discovery is eligible for the first readout. After readout lanes 1–3, `bridge.retain(data, dosage, probability)` returns a statistics dictionary and the indices of targets that remain active on the next left block. For right-block index j in 0..W−1, compute the population variance of `dosage[:, W+j]` over donors (`np.var` with axis 0 on the float64 right block, ddof 0). Keep exactly floor(2W/3) indices of largest variance, breaking ties by smaller j. At every discarded index both inherited statistics and all new left-block reads are zero. Columns stay in place. All right-block targets of the next panel are eligible.

Before masking discarded indices, `bridge.transfer` pools singlet evidence from the outgoing right block.''')
s=s.replace('Dosages are scored at commit and do not cross the boundary.', 'The selected indices affect counts and coverage. No dosage values or explicit index list are passed into the next call.')
s=s.replace('Readout is probed with projected counts including zeros.', 'Readout is probed with projected counts including zeros and again with transferred statistics on the same readout fixture.').replace('600 seconds','800 seconds')
s=s.replace('Compute these five errors separately in each lane.', 'Compute these five errors separately in each lane. Both library rows of each droplet count individually.')
p.write_text(s)
