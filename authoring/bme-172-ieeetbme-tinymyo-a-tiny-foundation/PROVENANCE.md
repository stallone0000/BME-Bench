# Private provenance • Stage 0

Matteo Fasulo, Giusy Spacone, Thorir Mar Ingolfsson, Yawei Li, Luca Benini, and Andrea Cossettini. “TinyMyo: a Tiny Foundation Model for Flexible EMG Signal Processing at the Edge.” IEEE Transactions on Biomedical Engineering (IEEE TBME), 2026. DOI 10.1109/TBME.2026.3736157. Supplied full text https://arxiv.org/pdf/2512.15729.pdf (v3, 17 November 2026, 12 pages). Read paper.txt including methods, tables and limitations. Source https://github.com/pulp-bio/biofoundation, git HEAD d4484feccf62eeec666380cb55b5d5b1d517cd71 verified against the seed. Local paper and checkout are links. No edits in checkout.

| Paper | Official implementation and benchmark use |
|---|---|
| III-A.1, Fig 1a, independent sliding projection, channel-major flattening and shared time origin | models/TinyMyo.py:154–221 PatchEmbedWaveformKeepChans and PatchingModule, :708–736 prepare_tokens, :737–775 forward. Preserved 20 samples/stride, per-slot identity, temporal index reset and padding exclusion. |
| III-A.2, Fig 1b–c, bidirectional rotary attention, residual MLP, linear patch decoder | models/TinyMyo.py:39–151,224–411,555–706. Copied into receiver.py, renamed and reduced to two 48-wide, three-head blocks (MLP ratio 2). Native reshape and eval MLP replace external helpers. No stochastic depth. Masked reconstruction and decoder are in the telemetry forward model. |
| III-A.3, Eqs (1)–(3) | tasks/pretrain_task_EMG.py:47–132 mask, unpack and weighted loss, criterion/pretrain_criterion.py:41–67 separate Smooth L1 means, config/experiment/TinyMyo_pretrain.yaml 0.50 and 0.1. Private train.py uses Bernoulli 0.5 masks on simulated EMG, same two means and weight. Offline fixed coefficients only at grading. |
| III-A.4–5 and IV-A, Fig 2/Table II | 2 kHz, 12–16 active channels, 20–450 Hz spectral fidelity. Adapted to short 200-sample windows also used for regression in III-B.2, Table V. Model configured in config/model/TinyMyo_pretrain.yaml. No participant data, commercial weights or HPC retraining. |
| III-B.1–2 and IV-B | models/TinyMyo.py:414–553 downstream heads. Motivation for electrode-specific waveform integrity. No task labels or gesture classifier. |
| III-C, IV-C, Table VIII, V | ARES/tests/test_networks/test_26_tinymyo_8ch_400tok.py is a separate deployment path. Limited wearable bandwidth motivates the telemetry extension. No claim to emulate GAP9 timing, integer arithmetic or clinical safety. |

The paper uses 1000-sample pretraining windows, larger networks and controlled recordings. The link, calibrated propagation and pickup model, stress conditions, inverse problem and engineering limits are new benchmark choices, addressing section V's open artifact question. The paper reports latency tradeoffs including 89 ms per 1 s classification window, and specifies no treatment or patient safety policy. This is retrospective phantom reconstruction. Source license Apache-2.0 included with institutional copyright and modification notice. No upstream checkpoint is redistributed.

## Reproduction details

A deterministic synthetic pretraining pass in the authorized CPU image produced the 40,820 scalar coefficients. See train.py and train.log. The generator uses band-limited random muscle groups with circular spatial spread. The scored physiological forward process uses different AR poles, delayed taps and corruptions. The benchmark does not load the paper's hosted weights. To regenerate parameters, mount this authoring folder at /lab in the built image, run python3 /lab/train.py and compare /lab/params with /workspace/params.

parity.py compares the vendored computation against the original class loaded directly from the pinned model file in the read-only repository mounted at /source. Native dependency replacements preserve evaluation semantics. results/parity.txt records maximum differences of zero for both forward computation and derivative. The upstream source hash and trained coefficient hash follow.
5f71aa5813c3a3cb65f5800844b11b05f75d7a7bc1c4ca185c63965e0013c935  models/TinyMyo.py
92731c29793a391f61f745622a97e8d8aaad0fa9984213cfb4a2615b518cbb35  params
