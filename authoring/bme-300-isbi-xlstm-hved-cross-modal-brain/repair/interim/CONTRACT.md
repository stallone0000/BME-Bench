# Joint follow-up recovery

## Exam and reference space

One call represents one independent synthetic postoperative brain MRI crop. The full crop is intracranial. All contrasts share the same anatomy, time point, grid and field of view. There is no temporal carry, slab overlap, resampling, scanner coordinate transform or causal window. Use the entire current exam. Tensors have no batch axis. Spatial order is z, y, x in increasing index order. The center of voxel (0,0,0) is the origin, with 1 mm spacing along each axis. The crop center is halfway between the two middle samples of each even axis. All evaluated crops are 28 by 28 by 28 voxels. Interface checks also use 12 by 12 by 12 crops with the same conventions.

Every scan array uses channels in this order.

| Index | Sequence |
|---|---|
| 0 | contrast-enhanced T1 |
| 1 | native T1 |
| 2 | FLAIR |
| 3 | T2 |

The target label is the dominant simulated compartment at the voxel center before blurring. Exactly one label applies. An enhancing voxel belongs to all three tumor regions. Cavity belongs to none.

| Label | Tissue | Whole (WT) | Core (TC) | Enhancing (ET) |
|---|---|---|---|---|
| 0 | unaffected parenchyma | no | no | no |
| 1 | nonenhancing or necrotic core | yes | yes | no |
| 2 | surrounding edema | yes | no | no |
| 3 | enhancing tumor | yes | yes | yes |
| 4 | resection cavity | no | no | no |

The field of view is centered approximately on a single dominant lesion, with center displacement up to 3 mm per axis. Typical whole-lesion diameters are 14–22 mm, with a roughly 9–14 mm core. Boundaries are irregular, orientation and shape vary, and compartments need not be concentric or connected. Enhancement can be patchy around a necrotic region. A fluid cavity can interrupt the rim. The calibration panel gives approximate pure-tissue intensity changes. It carries no voxel labels. Normal anatomy includes spatially correlated texture and gray/white interfaces.

Target images are clean, matched-resolution intensities in dimensionless scanner reference units. The registered normal-tissue estimate already has target resolution. Pathological change relative to this reference has local biological variability around the panel values. The change is subject to isotropic Gaussian partial volume at the reported standard deviation. Its discrete point spread function is normalized on each axis, with integer support from minus to plus floor(4 times the standard deviation + 0.5) samples. Half-sample symmetric reflection repeats the edge voxel. The clean target retains this blur. The unblurred additive change is zero in unaffected tissue. In other compartments the site-specific signature has a smoothly varying additive deviation of at most 0.032 in absolute value per channel. Add the blurred change to the atlas and clip to [0.02,1.45] to define the clean reference. The target has no wrap. Label conflicts at a voxel center resolve in descending priority of cavity, enhancing, nonenhancing core, edema, unaffected. The supplied signature and atlas are float32 versions of reference quantities. There is no exact inversion of missing tissue contrast.

Only the measured scan has the following additional effects, independently parameterized by sequence, in acquisition order.

* A positive receive gain multiplies the entire clean intensity. Its log is a smooth quadratic field, including arbitrary pure and mixed second-degree terms, with saturation at ±0.45. Coordinates for these fields run linearly from −1 to 1 between the outermost voxel centers along each axis.
* Phase encoding adds a scaled copy of this gain-weighted signal displaced by an unknown nonzero integer number of samples along y. A second copy with equal amplitude at the opposite displacement may occur. A half-period shift counts once. Both signs of the amplitude are possible, with total absolute replica weight below 0.22. A positive displacement d at output (z,y,x) samples (z,(y−d) mod Y,x), where Y is the y-axis length. All copies use the same original signal. No other axis wraps.
* The resulting real signal receives independent zero-mean Gaussian noise on real and imaginary quadratures before taking the complex magnitude. Local per-quadrature standard deviation is the supplied nominal value times a smooth spatial modulation in [0.55,1.75]. Absent channels are zeroed. No corruption maps are provided.

## Required workspace edits

Work offline in /workspace. Implement both static methods below. In fusion.py and branches.py preserve every byte through the line containing `# Extension`. Keep each method's decorator and signature and change its body. Use local imports for any added helper modules. Keep engine.py and memory.py byte-identical. Add Python or compiled helpers under /workspace with distinct names if needed. No other entry point is invoked. Complete compilation before verification.

The verifier imports engine.infer from a fresh isolated Python process with /workspace on the import path. It processes one exam at a time under torch inference mode. Use deterministic, case-independent inference, two CPU threads and at most 3 GiB total memory including the supplied runtime. No network, GPU, external files, hidden state between exams, mutation of inputs, replacement of supplied operations, changes to imports of existing modules, or interaction with the harness, tests or logs. The main worker has a 540 second timeout. The full suite including fresh-process checks has a 560 second execution limit inside the 600 second verifier. Standard output is reserved for transport.

Floating maps are ordinary finite CPU torch.float32 tensors without a batch dimension. The engine returns integer labels of shape S and a float32 image of shape (4,*S). Write S for the three spatial axes.

### fusion.GaussianBank.calibrate(scan, atlas, present, signature, noise, psf)

* scan and atlas have shape (4,*S). Scan contains nonnegative measured magnitude. Atlas is the matched estimate of the subject without lesion signal, in the clean units above.
* present is a length-four torch.bool tensor. True indicates an acquired sequence. At least one is acquired. Absent scan channels are filled with zero. Atlas and calibration are complete.
* signature has shape (5,4). Row index is tissue label, column index is sequence. Values are signed additive changes in clean intensity for a pure voxel relative to atlas, with an all-zero normal row.
* noise has shape (4,). Each value is a nominal per-quadrature noise standard deviation in scan units, between 0.014 and 0.042.
* psf is a Python float, the partial-volume standard deviation in mm, between 0.55 and 0.88.

Return (delta, sd), each (4,*S). Delta estimates the clean intensity change from atlas at target resolution in [-2,2]. Sd is the corresponding positive uncertainty scale in [0.005,1]. All channels are checked. The engine then replaces absent delta by zero and absent sd by one.

### branches.PairedGate.decode(delta, sd, present, signature, psf, local, context)

The first five arguments follow the definitions above. Local and context have shape (5,*S) in label order. Local is normalized voxelwise compatibility from the available calibrated contrasts. Context carries coarser spatial evidence on the same grid. The supplied spatial operator uses non-overlapping two-voxel pooling per axis, both directions on each spatial line with independent initial state, and trilinear interpolation with align_corners=False. The operator source specifies the fixed numerical transformations.

Return (synthesis, tissue), each (5,*S) in label order. Synthesis describes tissue fractions at imaging resolution. Tissue describes label evidence at the voxel center. Both must be in [0,1] and sum over labels to one at each voxel within absolute tolerance 0.0001. The fixed paired gate uses zero padding in its spatial convolutions. Denote its outputs by A and B in return order. The final fractions are 0.9 A + 0.1 B normalized over labels. Final images are atlas plus the fraction-weighted signature rows. Final label is the index of the largest channel of 0.9 B + 0.1 A, with ties resolved toward the lowest index.

## Binary assessment

The hidden suite has one acquisition regime for every nonempty subset of the four sequences. There are 192 independent exams with contrast-enhanced T1 alone, 160 with native T1 alone, 32 with FLAIR alone, 80 with T2 alone and 12 per multiple-sequence regime, 596 in total. Scanner and pathology conditions vary between regimes and exams. Every exam contains all three tumor regions.

The scored outputs come exclusively from engine.infer. Both method bodies must change in the Python syntax tree after ignoring the leading docstring. The verifier checks operator calls, repeated predictions in reverse order and fresh processes for bitwise equality, and the interface on a smaller crop. The verifier checks the frozen file bytes and the syntax tree outside those bodies. An unchanged starter, detached predictor, invalid map, exception or timeout fails. Each exam must have labels in 0 through 4, nested ET within TC within WT, and finite reconstructed intensity in [0,1.5] at every channel and voxel. Predicted and true masks must intersect for each of WT, TC and ET separately. The fraction of true label-0 voxels assigned to WT must be at most 0.02 in each exam.

Each exam contributes five losses, all lower is better.

1. For WT, use the size of the symmetric difference of predicted and true WT divided by the larger of 1 and the sum of their sizes. This is one minus Dice for nonempty truth.
2. Use the same loss for TC.
3. Use the same loss for ET.
4. Completion RMSE uses every voxel of the true nonzero-label region R, including cavity. Select all absent channels, or all four channels when none is absent. Take the square root of the mean squared difference of reconstructed and clean intensity over the Cartesian product of the selected channels and R.
5. Gradient RMSE uses all four channels. For each channel define e as reconstruction minus clean intensity. Include every directed edge from a voxel v in R to an in-bounds positive unit neighbor w along z, y or x, including neighbors outside R. Take the square root of the mean of (e(w) − e(v))² over all such channel-edge pairs. There is no padding for this metric. Units are intensity per mm.

Reconstruction is evaluated from float32 predictions against float64 targets using float64 arithmetic. Each regime loss is the arithmetic mean of its exam losses. Each pooled loss is the unweighted arithmetic mean of the 15 regime losses. The maximum column applies independently to every regime. All comparisons use unrounded values, inclusively. Reward is 1.0 exactly when every check passes, otherwise 0.0.

| Loss | Pooled ceiling | Maximum regime mean |
|---|---:|---:|
| WT Dice loss | 0.01935 | 0.0787 |
| TC Dice loss | 0.08835 | 0.27 |
| ET Dice loss | 0.1144 | 0.411 |
| Completion RMSE | 0.0281 | 0.057 |
| Gradient RMSE | 0.0184 | 0.0301 |
