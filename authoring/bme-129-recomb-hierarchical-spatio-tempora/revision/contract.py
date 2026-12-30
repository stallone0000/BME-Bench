from pathlib import Path
a=Path.cwd()
t=a.parents[1]/'tasks'/a.name
p=t/'environment/CONTRACT.md'
s=p.read_text().replace('P is 20–32','P is 20–24')
s=s.replace('All input and output tensors','All record and output tensors')
s=s.replace('Retained samples are separated by 1–3 nominal repetitions.', 'The first retained sample defines time zero. Successive separations are 1, 2 or 3 nominal repetitions with probabilities 1−q, 3q/4 and q/4 respectively, where q is 0.04–0.11 per run. The first sample has no preceding interval. All reported arrays use retained order, even across a gap.')
s=s.replace('Motion uses one of those profiles with weight 0.325–0.55 before multiplication by power. Power combines smooth variation with independent fluctuations.', '''Motion has a separate Gaussian spatial profile normalized to unit RMS over the 16 entries. The same profile outer product is used throughout a run, with weight 2.4–3.5 before multiplication by power. Motion power is a dimensionless fraction of that calibration. A quiet floor independently uniform on [0.012,0.048] per archive window is augmented by one Gaussian-shaped burst with peak increment 0.53–0.90, standard deviation 1.0–1.9 archive steps and real center between indices 1 and K−2. Sample the burst at integer window starts with no boundary renormalization. Neither the motion profile nor the burst clock changes under a local polarity reversal.''')
s=s.replace('Some recordings also lose regularly spaced rows or suffer a two-frame reduction in retention.', 'Some recordings also lose regularly spaced rows or have both retention probabilities divided by 1.8 for two consecutive windows. A lost row removes all its columns and channels. Masks in the record specify the actual losses.')
s=s.replace('All scan boundaries, weights, positional phases and patch conventions are those of the supplied source.', 'The supplied source defines all scan boundaries, weights, phases and patches. Each scan starts from zero in its own direction. The second scale uses nonoverlapping 2 by 2 spatial patches starting at (0,0) with no padding and retains the same time index. Coarse indices are patch indices, with row and column in the same order as at the fine scale.')
s=s.replace('It must have rank at most L-1, counting eigenvalues','It must have rank at most L-1, counting eigenvalues of the symmetric part')
s=s.replace('The three local limits'+s.split('The three local limits')[1].split('\n')[0],'Individual limits apply directly to each run regardless of packet or window length.') if 'The three local limits' in s else s
p.write_text(s)
p=t/'instruction.md'
p.write_text(p.read_text().replace('a moving subject','a brief burst of head motion'))
