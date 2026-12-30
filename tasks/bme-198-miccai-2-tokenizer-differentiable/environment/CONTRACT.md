# Compact multiphase CT memory

## Integration and resources

Implement `calibrate` below `# === Extension point ===` in `codec/svr.py` and `response` below that marker in `codec/tta.py`. Keep every byte through each marker and its line break intact. Leave `codec/__init__.py`, `codec/rma.py` and `codec/reader.py` unchanged. You can add Python helpers under `codec/`. The grader imports the two functions and independently reconstructs the memory and scores. It reads no standalone predictions.

Use finite dense strided CPU PyTorch float64 tensors for every input and output except the integer slot count. Preserve input tensors. Return ordinary tuples of the specified lengths. Work deterministically from each call's arguments with no persistent state between studies. On an interleaved repeat, both calibration outputs must agree elementwise within absolute 1e−12. Work offline with the installed packages. No accelerator, external data, additional installation or training is needed. Do not inspect tests, change fixed operators at runtime, alter the execution environment or interfere with grading.

The complete verifier has 600 seconds, two CPU threads and 3 GiB peak process RSS including verification. It checks twelve scored studies in six regimes of two studies each, plus an interleaved repeat and a minimum-size interface case. The latter uses T=6, H=W=16, M=1 and may repeat an identical phase. Only the twelve scored studies enter the conservation and quality checks. These are synthetic engineering tests.

## Acquisition

One registered four-phase study is available in full at calibration. The order is baseline, arterial, venous, delayed. Each phase has T slices and an H by W voxel grid, with 6 ≤ T ≤ 32 and H,W multiples of four in [16,48]. Indices start at zero. The axes in array order are slice, row and column. Positive x points to patient left, y posterior and z superior. The origin is the midpoint between extreme voxel centres. The field spans 260 mm across columns and 220 mm across rows. Spacing in array order is (s, 220/(H−1), 260/(W−1)) mm with 1 ≤ s ≤ 5. Corresponding indices identify the same registered site across phases.

The fixed `reader.patches` runs independently per phase. It maps each voxel to eight channels, numbered 0 through 7.

* Channels 0–2 are x, y, z, each linear from −1 at the first centre to +1 at the last.
* Channel 3 is attenuation clipped to [−1000,1500] HU and divided by 1000.
* Channels 4–7 are windows evaluated on original HU as clamp((HU−c)/w + 0.5, 0, 1) for (c,w) equal to (−550,900), (50,340), (400,1400), (100,140) in order.

Average each nonoverlapping 4 by 4 patch starting at the upper left without padding. A slice has N = (H/4)(W/4) patches in row-major order. The fixed contextualizer applies relative spatial attention on this flattened slice, then temporal attention at corresponding indices across its slices. Each uses identity projections, zero biases on the linear maps and scores given by the eight-channel dot product divided by √8 minus 0.5 times the squared key-minus-query index offset divided by the squared width. Widths are 0.74 spatially and 3.2/s through slices. Normalize by softmax over keys. No masks or wrapping apply. The final descriptor is 0.73 times the original patch plus 0.27 times the resulting context.

## Shared calibration

`codec.svr.calibrate(x, questions, gates, slots) -> (field, masses)`

* Input x is the concatenation of final descriptors along the slice axis, shape [1,4T,N,8]. Write P = TN, L = 4P and X[p,i] for the descriptor at flat index pP+i, where phase p is 0 through 3 and track i = tN+n for slice t and patch n within that phase.
* Questions [M,4] have 1 ≤ M ≤ 128, components in [−5,5], in x, y, z and attenuation order. Gates [M,3] are strictly positive with each row summing to one in fine, pair, quartet order. Each question and gate row is reused across phases.
* Slots is 24. Return shared field logits [24,L] in [−60,60] and mass logits [42] in [−20,20]. Calibration requires no gradient.

The following fixed operations define `reader.series_pack(x, field, masses, gates)`.

1. For slot r and track i, saliency is log(sum over p of exp(field[r,pP+i])). Only the **two** tracks with greatest saliency survive per slot. Smaller i wins a tie. Apply a unit-temperature softmax over those two saliencies, assigning exactly zero elsewhere. A track may appear in several slots. This support and the weights A[r,i] are identical for every channel and phase.
2. At each phase p, raw fine slots are V[p,r] = sum over i of A[r,i] X[p,i]. These occupy positions 0–23. Positions 24–35 are arithmetic means over consecutive disjoint pairs of fine slots. Positions 36–41 are arithmetic means over consecutive disjoint quartets of fine slots. Both partitions start at slot zero. Pool all eight raw channels before computing enhancement.
3. Within each block independently, let b be the softmax of that block's mass logits. Prior[m,r] is b[r] times the corresponding gate entry for question m. All phases share this [M,42] prior.
4. For each of the 42 positions independently, start with peak = 0. At phase p let delta = V[p,r,3] − V[0,r,3]. If delta is strictly greater than peak, replace peak by delta. Otherwise retain its old value. The emitted descriptor equals V[p,r] except that channel 3 is V[p,r,3] + 2.5 times the updated peak. No clipping or window recomputation follows. The peak cannot decrease during washout. The first output of `series_pack` stacks these descriptors as [4,42,8]. The second is prior.

### Conservation

Use the fine block probabilities b alone, before the gate, question weighting and peak update. For channels 0,1,2 at baseline and channel 3 at **each** phase require

```text
abs(sum_{r=0..23} b[r] V[p,r,c] − (1/P) sum_{i=0..P−1} X[p,i,c]) ≤ 2e−8
```

All seven equalities must hold within this absolute tolerance on every scored study. These preserve the centroid and mean contextualized attenuation over equal-volume patches, including the background.

## Differentiable readout

`codec.tta.response(values, questions, prior) -> (z, y, j)`

Each call uses one emitted phase, values [1,42,8], and questions and prior as above. Write D = values[0]. For each question m define

```text
u[m,r] = dot(questions[m], D[r,0:4]) + log(prior[m,r])
z[m]   = log(sum_r exp(u[m,r]))
y[m,c] = sum_r exp(u[m,r] − z[m]) D[r,c]
j[m,c,d] = partial y[m,c] / partial questions[m,d]
```

All logarithms are natural. The first two results agree with `reader.read`. Return z [M], y [M,8] and j [M,8,4] in question order. Hold values and prior fixed in the partial derivative. Rows are independent. The first four channels of each j form a symmetric positive semidefinite matrix. Maximum absolute asymmetry must be at most 1e−10 and the minimum eigenvalue of its symmetric part at least −1e−10.

Support reverse differentiation of all three outputs, including j. For these tests x, questions, gates, field and masses are five independent gradient leaves. They flow through the fixed packer and your readout without recalibration. Treat selected indices as fixed during backward and differentiate the earlier peak on a tie. Gates vary independently, with no renormalization. Readout tests can use arbitrary in-range field and mass logits including ties and extremes, questions up to M=128, and gates multiplied columnwise by positive factors in [0.8,1.7]. No conservation constraint applies to such test logits. The verifier compares the three outputs and all five gradients of the sum of their elementwise contractions with fixed standard normal cotangents against independent autograd. Every checked entry must have absolute error ≤ 2e−9 + 2e−8 times the absolute reference value. Missing gradients fail.

## Quality and reward

For the dense target use all P raw tracks X directly, with the same running peak update on each track and uniform prior 1/P for each question. For the compact side the verifier reconstructs the emitted descriptors and priors from the submitted logits. It uses fixed reads and query derivatives on both sides. Define Δz, Δy and Δj as compact minus dense outputs stacked in phase order.

The study error for each row below is the root mean square of all indicated entries, equally weighted. The pooled statistic is the arithmetic mean of the twelve study errors. For **each** of the six regimes, the worse of its two study errors must also meet the common worst limit in that row. These five worst limits equivalently apply to every study. Comparisons are inclusive on unrounded values.

| Group | Entries | Pooled limit | Worst limit |
|---|---|---:|---:|
| Log evidence | Δz, 4M | 0.00855 | 0.01150 |
| Location | Δy channels 0–2, 12M | 0.00990 | 0.01355 |
| Attenuation and windows | Δy channels 3–7, 20M | 0.00565 | 0.00736 |
| Query sensitivity | Δj, 128M | 0.00924 | 0.01140 |
| Enhancement curve | Δy[p,m,c] − Δy[0,m,c] for p=1,2,3 and c=3,7, 6M | 0.00204 | 0.00290 |

Reward is 1 only if every integration, resource, numerical, conservation, pooled and regime check passes. Otherwise it is 0. The public smoke example checks shapes only.
