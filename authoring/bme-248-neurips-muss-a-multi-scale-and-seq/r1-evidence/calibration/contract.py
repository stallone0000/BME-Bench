from pathlib import Path
a=Path(__file__).resolve().parent
root=a.parents[1]
d=root/'tasks'/a.name
s=(root/'easy-pool'/(a.name+'__round-0')/'environment/CONTRACT.md').read_text()
s=s.replace('# Spatial count reconstruction','# Spatial multiome reconstruction from unindexed image stacks').replace('a fresh frozen evaluation model for each batch','a frozen evaluation model for each call').replace('The whole evaluation has 600 seconds, two CPU cores and a 3 GiB working budget.', '''The whole evaluation has 600 seconds, two CPU cores and a 3 GiB peak resident memory budget (Linux process VmHWM including the scorer, at most 3,145,728 KiB). Run in the grader process without subprocesses. The container has 4 GiB total memory.''')
s=s.replace('N independent square fields','N square fields').replace('N=160','N=112').replace('The tiny public example uses smaller dimensions.', '''There are also unscored integrity probes with N=12 at otherwise scored dimensions and with the small example dimensions (N=1, H=3, K=2, P=3, G=4, M=1).''')
s=s.replace('in each native frame','in native frames, indexed by stack row then round')
s=s.replace('Unknown positive feature efficiencies distort these proportions within a field and channel before renormalization. Counts fluctuate by Poisson sampling. A common cell-size effect contributes to depth across acquisitions. Channel-specific noise and spatially correlated capture loss also affect depth.', '''In channel c the resulting row q is multiplied elementwise by positive batch and field feature efficiencies, then divided by its sum. For each feature f the observation is conditionally Poisson with mean equal to this final proportion times local expected total depth. Each feature efficiency is constant over the sites of that field in that channel.

At tissue site u in field i, expected total depth is a product of channel scale, a shared cell size, a spatial capture factor and local channel noise. RNA depths have two more factors, a site-specific transcriptional activity shared across the three RNA rounds and a strip-by-round reagent delivery factor. Activity varies independently of cell size and its dispersion can change between strips. A weak wash affects one unknown RNA round in each strip, with abrupt changes between strips. Spatial capture can include contiguous dropout patches. These effects apply before cropping.''')
s=s.replace('## Frames and edges','''## Field identity and conservation

There are W=4 fields in each contiguous strip of rows (W=1 for the tiny example). All four channels cover the same fields. Row i of atac identifies the anchor field. For each RNA round separately the stack rows within each strip have been permuted independently. No field is lost or duplicated. Row indices in different stacks carry no correspondence information within the strip.

For anchor row i and RNA round m, return one integer code C=72d+j in [0,72W−1]. The displacement d=floor(C/72) selects the RNA row

    r = W floor(i/W) + ((i mod W + d) mod W).

The pose j=C mod 72 maps rna[r,m] to anchor i. Thus d=0 selects the same row. For each strip and round, the selected rows must be a permutation of the strip. Reuse or omission fails even when two images are indistinguishable. This row convention has no bearing on spatial coordinates.

## Frames and edges''')
s=s.replace('Sites at the same mapped coordinates','Within a field, sites at the same mapped coordinates').replace('The target code is the generating transform','The target code is the generating correspondence and transform').replace('in the original field order','in anchor field order').replace('integer dtype and the codes above','integer dtype and the combined field and pose codes C above')
s=s.replace('## Evaluation','''## Integrity probes

The original layers.py and assay.py and the encoder.py prefix ending immediately before the indentation of `def reconstruct(` must match the starter bytes. Preserve the method name and callable signature. Each call must run the model on the exact positional tensors from `assay.tokens(panel)` in order, without an unseen gene mask, including the last encoder layer and prediction head. The model state, buffers and input dictionary including arrays must remain unchanged. The scorer monitors the forward path and checks the returned values on every batch.

One ordinary 12-field probe is also evaluated with the same inputs on an alternate frozen calibration. The alternate negates the output projection weight of the count head and reverses the output rows of the gene-to-peak value projection weights in the cross-attention layers. Mean absolute change in p across all entries must exceed 0.015 or the fraction of changed combined codes must exceed 0.05. Repeats with identical inputs and weights, including after unrelated calls, must agree within maximum absolute error 1e-12 for p and e and exactly for codes. Probes can include ambient fraction up to 0.35, zero fields, missing signal in a round, counts capped at one per feature and counts amplified 25-fold. All output and execution rules apply to probes. Only the scored batches contribute to accuracy.

## Evaluation''')
for i in range(5,1,-1):
 s=s.replace('\n%d. '%i,'\n%d. '%(i+1)) if i>3 else s
s=s.replace('3. Held-out','4. Held-out').replace('2. Sparse','3. Sparse').replace('1. Frame error is the fraction of all N×3 codes unequal to the true native-to-anchor code.', '''1. Link error is the fraction of all N×3 assignments with the wrong RNA row, regardless of pose.
2. Frame error is the fraction of all N×3 combined codes C unequal to the generating codes. A wrong link always counts here.''')
s=s.replace('all five axes','all six axes').replace('| Frame error |','| Link error | 0.2 | 0.31 |\n| Frame error |')
(d/'environment/CONTRACT.md').write_text(s)
