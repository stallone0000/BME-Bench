# Private Stage 0 record

## Source identity

Diya Dinesh, Adrian Krieger, Changseob Song, Dongho Park, Aaron J. Young and Inseung Kang. [Generating Personalized Lower-Limb Kinematics Across Walking Speeds Using Subject-Conditioned Diffusion](https://arxiv.org/abs/2607.07533v2). arXiv, cs.RO, 2607.07533v2, 30 November 2026. The supplied full text identifies this preprint.

The seed's venue and DOI identify a different work, cited as [21] in the supplied paper. See Tan et al., [GaitDynamics: a generative foundation model for analyzing human walking and running](https://www.nature.com/articles/s41551-025-01565-8), Nature Biomedical Engineering 10, 1659–1671 (2026), DOI 10.1038/s41551-025-01565-8.

The seed repository is [kyeongminlim8128/gait_diffusion](https://github.com/kyeongminlim8128/gait_diffusion). Local HEAD matches `1a0c2612411e724220f5a18ab7cfa88e30b3c154`.

## Gate decision

The required official implementation is absent from this commit. `NOTICE` lines 4–12, 19–22 and 31–33 distinguish the inherited backbone from the follow-up author's reimplementation. `README.md` lines 43–47 describe a standalone synthetic reproduction with backbone integration and real-data reproduction still pending. The repository contains substantive code. The blocker is attribution and source eligibility under Stage 0 and Law 3. No ARM64 runtime or memory failure is inferred.

## Paper mapping to the third-party reproduction

Paths below are relative to `subject_diffusion/src/`. This mapping documents correspondence only.

| Full-text location | Code and scope |
| --- | --- |
| II.A, Eqs. 1–3 | `models/residual_diffusion.py` implements target minus source in training_outputs and adds a sampled residual to the source in generate. |
| II.B–C | `data/camargo.py`, `data/pairing.py` and `config.py` cover cached inputs, splits, training-set normalization and within-subject pairs. The study uses 30 s at 20 Hz, bilateral sagittal hip, knee and ankle angles, with no event alignment between trials. The synthetic generator largely holds cadence fixed across speeds. |
| II.D.1–2, Fig. 1, Eqs. 4–5 | `models/conditioning.py` encodes gait with a normalized bidirectional recurrent embedding and speeds with source, target, difference and stabilized ratio. `models/denoiser.py` combines noisy residual and source with timestep-dependent feature modulation. This standalone block is separate from the fork's root `model/dance_decoder.py`. |
| II.D.3, Eq. 6, II.E | `diffusion/gaussian.py` supplies variance-preserving forward noise, clean residual estimation and implicit sampling. `models/residual_diffusion.py` connects the denoiser to this sampler. The paper uses 1,000 noise levels and 100 inference steps. |
| II.D.3, Eq. 7, II.E | `losses.py`, `config.py`, `train.py` cover knee-weighted noise, residual, identity and subject losses. The paper gives auxiliary weights 0.1, 0.5 and 0.1. The reproduction uses its own speed-gap weighting and near-identity mask. |
| II.F, III.A–C, Tables I–IV | `metrics.py` and `train.py` provide partial evaluation. The paper uses side-specific shifted hip events, greedy cycle matching, 101-point profiles, subject ranks, bilateral median-filtered stride durations for cadence and inter-joint regression R². The code uses left-hip boundaries and cadence, raw-array rank errors and flattened correlation. It lacks the matched bilateral cycle and coordination protocol. |
| II.G, III.D, IV.B–G | The paper compares matched transformer, convolutional and loss ablations. The scaffold's `smoke_test.py` checks synthetic performance against copying the source. Neither this check nor the paper establishes controller safety. |

The study trains on 13 able-bodied subjects, validates on 4 and tests on 5 plus 19 stroke participants without stroke-specific fitting. Stroke cadence comparisons restrict target speeds to the overlapping range. The paper explicitly limits conclusions to sagittal kinematics and related statistics. Synchronized kinetics, physical consistency and downstream device control remain unvalidated.
