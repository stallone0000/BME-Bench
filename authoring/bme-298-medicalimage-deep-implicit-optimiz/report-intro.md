# Role A repair report for paired cardiac registration

## Repair and fit

The original oracle reproduced the independent failure on the original 72 pairs, with 57/73 checks passing and pooled area error 0.038671. The repair retains the acquisition generator, individual pairs, five losses, physical guards, interface checks and scoring engine. The contract now makes the repeated-call tolerance explicit. Both sets of error ceilings were tightened together in the contract and the verifier after the improved solver cleared the old limits by excessive margins.

The input is paired synthetic short-axis tagged MR with tag-cycle ambiguity, spatial phase drift, differential wall thickening and torsion. Twelve acquisition regimes cover motion scale, tag anisotropy, phase inhomogeneity, noise, dropout, interfering tissue, track corruption, hyperdynamic contraction, regional dysfunction, fading and compound stress. Each regime has six pairs. Measured tracks and reconstructed harmonics provide complementary observations of the same motion. The wall and strain losses include attenuated tissue. The tag loss excludes the acquisition dropout sector. Every pair faces full-wall orientation and displacement checks.

The oracle estimates geometry from the fixed mask. The radius is centered and scaled by the measured wall distribution. The radial basis includes quadratic terms and a constrained cubic correction on the dominant thickening modes. Extrapolation flattens beyond the wall, and tapering starts inside the cavity. In the noiseless projection test on the same angular model, adding curvature lowered pooled area error from 0.032567 to 0.002186 and R09 from 0.047811 to 0.002253.

A deterministic three-track consensus fit and robust reweighting anchor the large-scale motion before any dense observations. A pilot with only the track initialization and circular fit slipped by whole cycles on additional exploratory seeds. Short-range complex phase increments now refine slopes around the sparse estimate with shared weights and strong regularization. Mask-normalized smoothing protects both boundaries. The circular fit uses the two phase residuals together and carries spatial consistency weights from smoothed observations into the last unsmoothed fit. This limits the influence of coherent ghosts even when one direction happens to agree. No regime labels or hidden phase fields enter the encoder.

The development diagnostic in repair/prior.log uses the same encoder weights and registration code, with a single PyTorch thread. The last column is wall error inside W. Only the diagnostic scorer uses W. Mean error there fell from the independent report’s 1.55–2.08 mm range to 0.140–0.235 mm.

| Regime | Original wall mm | Repaired wall mm | Repaired inside W mm | Original area | Repaired area |
|---|---:|---:|---:|---:|---:|
| R06 | 0.401029 | 0.070796 | 0.154172 | 0.055880 | 0.010847 |
| R07 | 0.381316 | 0.139986 | 0.235154 | 0.056115 | 0.013814 |
| R12 | 0.353531 | 0.110584 | 0.139655 | 0.051150 | 0.013899 |

## Engine and isolation

PROVENANCE.md maps the paper and pinned upstream files to the adapted code. The official imaging image runs PyTorch on CPU without weights, patient data or accelerator reservation. The starter retains the large-kernel block. The oracle replaces its forward path with paired material-coordinate descriptors at full and half resolution. The upstream solver remains essential. The worker passes only numeric features to the scoring process. It has no scored displacement interface. Source digests protect the engine. This is a process boundary within a common container, with the usual Harbor trust assumptions.

Each registration uses two passes of the multiscale free-form solver with 10 coarse and 8 fine steps per pass. The intervening track loss trains the feature readouts through both scales of the implicit backward operation. The private path test checks the bilinear sampler and derivative against native interpolation, scores truth against itself, measures both feature gradients and disables the readout update in a diagnostic process to quantify its effect. The effect is small for these features. No diagnostic modifications are present in scored runs.
