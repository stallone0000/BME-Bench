# Source audit

Damiano Sgarbossa, Cyril Malbranke and Anne-Florence Bitbol, “ProtMamba: a homology-aware but alignment-free protein state space model”, Bioinformatics (2025), DOI 10.1093/bioinformatics/btaf348 (journal metadata from seed). The linked full text is the May 25 2024 bioRxiv version, DOI 10.1101/2024.05.24.595730. Section and figure references below use that version. The paper's availability link uses the shorter project name. The seed checkout at https://github.com/bitbol-lab/protmamba-ssm names and links this exact preprint. Git HEAD verified as 4dfb7e199542a88babbc4f6b724b09dad8eeacbb. The three local links point at the prefetched files and checkout.

| Full text | Checkout at this revision | Role |
|---|---|---|
| §2.1 items 1,3,4, §2.3 and Fig 1 (pp 3–5) | ProtMamba_ssm/utils.py constants, clean_sequence, encode_sequence, tokenizer; dataloaders.py sample_sequences; fim.py AbstractFIM.apply and MultipleSpanFIM.split_sequences | Unaligned family concatenation, separators, numbered spans, restored coordinates. Fixed windows replace the training sampler (truncated Poisson mean one, up to five starts and lengths relative to next start). Follow code for no EOS on unmasked rows. |
| §2.1 item 2 and §2.2 (p 3) | ProtMamba_ssm/modules.py MixerModelWithPosids.__init__, forward, create_block, MambaLMHeadModelwithPosids | Half-width token and position tables, concatenated input to recurrent blocks. The selective scan is an imported external dependency, not an equation printed in this paper. Use the positional front end and a reduced diagonal input-dependent scan for numerical testing. |
| §2.2, Fig 4 | train.py, configs/default_config.yaml, ProtMamba_ssm/trainer.py compute_loss, EarlyStoppingCallback | Context warmup from 2048 to 131072 tokens, shifted cross entropy and checkpoint rollback. Training 107M parameters on 195 billion tokens is outside this systems test. |
| §3.1, Fig 2 and Figs 6–7 | ProtMamba_ssm/utils.py find_fim_indices and compute_metrics, trainer.py | Paper compares exp(mean cross entropy) by context depth, full vs appended span and span size. Here measure numerical distortion separately on the full scan and at masked readouts and row boundaries. |
| §3.2 displayed unnumbered log likelihood difference F(i, x_i, C) = log p(x_i ∣ C) − log p(x_i^WT ∣ C) and Table 1, Figs 8–12 | tests/proteingym/proteingym.py mutational_landscape, add_retrievals, evaluate_one_csv | Spearman evaluation, not run. |
| §§3.3–3.4, Fig 3 and Figs 13–18 | ProtMamba_ssm/utils.py prepare_target, prepare_tokens, generate_sequence; tests/generation/{sample_sequences,score_sequences}.ipynb | Activity ROC and novelty, family and structure checks are downstream studies, not part of the kernel. No dedicated reproduction of §3.3 identified. |

The paper gives no clinical safety bounds. §4 describes limitations of the experimental validation. No clinical, functional or fitness claim is made here. Only synthetic sequences, no biological prediction head. The low-bit format, numerical stress coefficients, error bounds and optimization are benchmark extensions, not reported paper results. ARM64 CPU has PyTorch and NumPy, no mamba_ssm. This is a small offline activation-storage kernel, not a reproduction of training or a use of the bundled example checkpoint. Apache 2.0 license retained.

## Vendoring details

* ProtMamba_ssm/utils.py lines 7–53 and 56–82 provide the vocabulary, mask IDs and tokenizer in core/utils.py. The unused I/O dependency and other utilities are excluded.
* ProtMamba_ssm/fim.py lines 1–41, 107–117 and 164–end provide the abstract batch setup, apply, subclass setup and split_sequences in core/fim.py. AbstractFIM and MultipleSpanFIM become SegmentBatch and SpanBatch. The intervening stochastic span sampler becomes a lookup of caller-specified intervals. The pack entry point, including the equivalent of the raw offset preparation in dataloaders.py, is the first student extension.
* ProtMamba_ssm/modules.py lines 440, 443–448, 455–456, 458–460, 462–465 and 511–512 supply the retained constructor, embedding tables and forward concatenation in core/modules.py. MixerModelWithPosids becomes PositionBlock with unused forward arguments removed. calibrate supplies synthetic weights and the post-embedding numerical block. compress is the second extension.
* The unmodified root LICENSE is distributed with the excerpts. There is no upstream NOTICE file.

## Round 1 extension

The upstream checkout and vendored code sections remain unchanged. The fixed-size archive now supports a base-only reader and an enhanced reader of the same bytes. The switch discrepancy compares their retained states at decoder restart points. A second reduced recurrent block combines adjacent full-reader channels. The handoff cost covers the immediate pre-boundary context and emphasizes the final token. These choices extend the numerical storage test. Their coefficients, channel grouping, checkpoint protocol and error limits are benchmark definitions. No pretrained checkpoint or biological activity model participates.

## Round 2 extension and scope

Rechecked the prefetched PDF, text and read-only checkout at the same commit. Section 2.3 specifies a maximum patch length of 0.2 times the distance to the next start or row end. The benchmark supplies intervals directly and also exercises denser edge cases. The implementation retains the upstream split, index restoration and embedding concatenation listed above.

The revised deployment measures the error of two cached-state reads in place of whole-stream U and V energy. At preview ticks beginning at 27 and full ticks beginning at 35, the input-dependent readout at the current token queries its own retained state from sixteen tokens earlier. These clocks, the 16-token delay and accuracy targets are benchmark choices. They exercise long-context state retention and input-dependent projections from the reduced block. The cache protocol and optimizer do not appear in the paper. The paper’s span serialization, row-local positions and positional embedding path remain unchanged. The scored outputs are numerical errors on synthetic activations only.

## Round 3 numerical repair

The prefetched links were already present. Rechecked the 22-page PDF, the text of §§2–4, the tokenizer, split and positional path in the pinned checkout and its Git HEAD. No change to the vendored source. The two delayed cache reads now each project the retained lane states with the current token's readout vectors and pool the signed projections with equal unit-norm weights before measuring error. The underlying span, embedding and time conventions are the same as above. The cross-channel monitor, archive, reduced scan and optimization targets are engineering extensions for synthetic numerical testing. They measure fidelity of saved activations only. There is no trained biological model, assay inference, sequence design or external dataset in the task.

## Evolution Round 2 after the solved archive

The historical headings above include internal repair numbers. The source for this evolution step is the task saved as __round-1. Rechecked checkout 4dfb7e199542a88babbc4f6b724b09dad8eeacbb, including the positioned split in fim.py and the embedding concatenation at modules.py line 512. The four core starter files and the distributed license are byte-identical to the archived task. Shifted readout indices follow the serialized relocation order.

The switched third trajectory, refinement bandwidth window, two-component delayed readout and checkpoint contribution to handoff are synthetic deployment constraints. These are numerical fidelity tests on saved activations. No new weights, datasets, training, design, generation or functional evaluation were introduced.
