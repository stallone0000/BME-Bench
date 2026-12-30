# Source record

Michelle M. Li, Kevin Li, Yasha Ektefaie, Ying Jin, Yepeng Huang, Shvat Messica, Tianxi Cai and Marinka Zitnik. “Controllable Sequence Editing for Biological and Clinical Trajectories.” ICLR 2026. [Full text](https://arxiv.org/pdf/2502.03569v3.pdf), arXiv 2502.03569v3, 9 March 2026. No DOI supplied in seed. The paper header takes precedence over the older README citation.

Official [repository](https://github.com/mims-harvard/clef), verified HEAD `5fd73f9e77d07f27446b024185c40c5dbefe093a`. Local links paper.pdf, paper.txt and upstream-repo point at the shared read-only material.

| Paper location | Source at pinned revision | Execution and interpretation |
|---|---|---|
| §3.1 Definitions 3.1–3.3 and problem 3.1, Eq. 1, §§5.1–5.2 | model/model_utils.py loop_batch (time_skip and patient action selection), convert_dates, model/model.py CLEF.encode_inputs | Destination action and timestamp, no simulated intermediate points. Immediate and skipped draws share one encoder. |
| §3.2, Eqs. 1–2, Appendix A.3 | model/model.py TransformerEncoder, DateTimeEmbedding, SinusoidalPositionalEmbedding, CLEF.calc_time_delta, encode_inputs | Causal transformer over lab histories, calendar differences, shared linear condition decoder applied twice as in code, product, projection and GELU. Year embedding indexes sequence positions in the released code. |
| §3.2 Eq. 3, Appendix F, §5.6 Fig. 7, Appendix C.2.4 | model/model.py CLEF.forward and inference_edit, model/edit.py edit | Code uses masked history mean instead of last sample, a variant mentioned in F. Preserve this choice with a finite history. NaN leaves a rate untouched. Extend direct replacement to log-relative edits with evolving scope and repeat the prediction/append loop. |
| §§3.3, 4.2, 5.4–5.6, Eq. 4, B, C.2–C.4, Table 5 | model/edit.py edit, model/model_utils.py calc_metrics, data_prep/create_counterfactual_cohort.py | Evaluate conditional branches and propagation into unedited channels. Synthetic paired potential outcomes are known by construction. No identification claim from observational patients. |
| Appendix D.1 Eq. 5, D.2–3 | model/model_utils.py get_loss_func, loop_batch, model/train.py | Use the MSE alternative for a small frozen transformer calibrated once on synthetic lab transitions. No external weights, records or training at verification. |

The inverse problem, temporal covariance, aliquot mixing, analytical offsets and scoring are benchmark extensions. They are not reported experiments. No patient-specific recommendations, biological perturbation design or deployment. Upstream has no root license file at this revision. Positional and transformer source acknowledgments in model/model.py refer to TransformEHR and PyTorch examples. The cleaned extract removes links, optional backbones, ablations and unused routines.

## Execution details

Source line numbers refer to the pinned checkout. The vendored class in environment/model.py retains the transformer path of model/model.py lines 12–181, specifically the input-mask and date utilities, condition fusion, inference_edit and rate projection. Lines 184–300 supply the positional, calendar and transformer classes. The extract specializes to eight labs, four condition features, two attention heads and one layer. It uses a nonmutating masked fill, additive negative-infinity padding mask and model-dtype attention mask. The unneeded forward, conditional alternatives, training CLI, foundation-model imports and unused positional fallback are excluded. The original edit loop at model/edit.py lines 19–68 and time conversion at model/model_utils.py lines 431–448 inform the destination calendar alignment. The task extends that loop with explicit six-draw windows, time-varying relative interventions and two distinct feedback histories.

The private calibrate.py used PyTorch with seed 311, 3,100 AdamW updates, synthetic correlated response targets in ratio space and MSE. It can run in a scratch directory with the public model on the Python path. The only distributed product of this fitting step is a frozen numeric state dictionary in panel.npz. It was generated in the authorized base image. No pretraining download or upstream patient data is needed. The document's zero-shot studies motivate edits on held-out patient trajectories, without implying reproduction of reported clinical accuracy.

## Round 1 scope

The extraction, numeric parameters and paper-to-source map above still apply. The original transformer and masked-mean decoder remain byte-identical outside the extension. The two recursive branches implement the autoregressive intervention setting in §3.1 and §5.6, retaining the upstream handling of missing history and destination time.

The staged release clock, pair assignment, matched sample splitting, chamber retention, bridge response and uncertainty model are new synthetic instrument assumptions for this benchmark. They are absent from the upstream clinical data and paper. The new inverse estimation objective tests how those effects propagate through conditional neural forecasts and selective withholding. It does not establish performance on a physical instrument or real patient population.

## Round 2 scope

The pinned checkout was rechecked at the same commit. The public model and checkpoint remain byte identical to Round 1. The predicted ratio, masked history, action fusion, calendar and intervention replay still follow the source map above. The two paths are necessary for the branch contrast. Indirect laboratory changes flow through the recursively updated transformer input, including earlier irreversible estimates.

The unobserved inlet orientation, capture and elution with a finite capacity wall inventory, paired equal-volume readout, calibration banks and timing of reports are synthetic measurement and evaluation assumptions. The conserved amounts are normalized per lab and per chamber volume. The simulator has no clinical deployment claim. It uses a latent bridge recovery score alongside temporal and branch-specific accuracy. Neither the additional hardware nor its parameter ranges are attributed to the paper.
