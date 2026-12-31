# Private source record

Giovanni Palla, Sudarshan Babu, Payam Dibaeinia, James D. Pearce, Donghui Li, Aly A. Khan, Theofanis Karaletsos and Jakub M. Tomczak. *Scalable Single-Cell Gene Expression Generation with Latent Diffusion Models*. Proceedings of the 43rd International Conference on Machine Learning (ICML), PMLR 306, Seoul, 2026. arXiv:2511.02986v2, 1 June 2026. https://arxiv.org/pdf/2511.02986v2.pdf . No DOI in seed. See title page and pp. 3–9, 15–18, 22–29 in linked full text.

https://github.com/czi-ai/scldm at 3be2f3a7f2ad11f262b8f58cc8eecea90b46e8e6 (HEAD verified locally). MIT notice retained. Paths below relative to src/scldm/.

| Paper | Implementation and scope |
|---|---|
| §3.1 (1), §3.3 stage 1 | vae.py TransformerVAE.forward/encode/decode, models.py VAE.loss and training_step. Fixed latent size and exchangeable gene-labelled conditional likelihood. Here the posterior is over frozen latent exemplars, no KL training. |
| §3.2 (2–3), Appendix C properties 3–4 | layers.py CrossAttention, CrossAttentionBlock, MLP, nnets.py Encoder and Decoder. Use the actual Decoder, projecting latent tokens then unpooling with gene embedding queries. Trim to zero intermediate self blocks, replace unmasked flex attention by CPU SDPA. |
| §3.2 (4–5) | datamodule.py tokenize_cells, layers.py InputTransformerVAE, ProjectionConcat. Expressed-token filtering and PAD are encoder conventions. Our inverse problem instead scores measured zeros explicitly and separates unassayed genes. |
| Appendix E.1 (13–16) | stochastic_layers.py NegativeBinomialTransformerLayer.forward, distributions.py log_nb_positive, models.py VAE.loss. Unit library decoder means, per-gene theta = inverse alpha. Remove unused log_prob in the head which tries to call a distribution method on a tuple. |
| §3.2 (6), §3.3 stage 2, Appendix J | nnets.py DiT.forward_with_cfg_joint, transport/path.py ICPlan, transport/transport.py Transport.training_losses, models.py LatentDiffusion.sample. Separate generative experiment, outside this reconstruction task. |
| §4 Table 1, §4.2, App I.8, K.3 | models.py VAE.shared_step and inference, evaluations.py MMDLoss and wasserstein for population comparisons. Paper tests reconstruction on Dentate Gyrus, Tabula Muris and HLCA, joint generation on perturbation panels and embedding classification. Here use a controlled reconstruction phantom with known hidden cellular states, additional spatial and technical confounding and novel metrics. |

The impact statement requires experimental validation before clinical use. This is an in silico measurement benchmark only. No real interventions, patient decisions, original training data or large checkpoints. The small deterministic decoder calibration and structured inverse problem are benchmark extensions, not published weights or a reproduction of diffusion training.

## Round 1 extension

Rechecked the pinned revision, decoder and stochastic head. The Round 1 starter retains the prior decoder, cross-attention layers, count head, calibration and license byte for byte. The pairing, index-read noise, variable registration, repeated reagent lots and split-site risk are benchmark-specific simulation and evaluation choices. They are not claims about the paper's laboratory protocol. The reference evaluates the gene-specific NB state-dependent log mass algebraically using means and inverse dispersions from the upstream path. The independent score uses the frozen full-panel proportions on the withheld subset.

## Round 2 extension

Verified the same pinned revision locally. The check in `r2/preflight.py` compares the decoder, attention, count head, calibration, smoke fixture, Dockerfile and MIT license with the archived task byte for byte. The new two-cycle registration, reversible capture contrast, cartridge polarity and discordant-cell loss are simulated benchmark extensions. The synthetic buffer and tag conventions describe this phantom only. The inference target is still the upstream decoder's clean full-panel expression at physical cells.
