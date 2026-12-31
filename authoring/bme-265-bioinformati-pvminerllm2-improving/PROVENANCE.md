# Stage 0 grounding — private

Samah Jamal Fodeh, Linhai Ma, Ganesh Puthiaraju, Srivani Talakokkul, Afshan Khan, Elyas Irankhah, Sreeraj Ramachandran, Ashley Hagaman, Sarah Lowe and Aimee Roundtree. “PVminerLLM2: Improving Structured Extraction of Patient Voice via Preference Optimization.” *Bioinformatics* (2026). [DOI 10.1093/bioinformatics/btag917](https://doi.org/10.1093/bioinformatics/btag917).

Venue, publication year and DOI come from the seed. The supplied [full text](https://arxiv.org/pdf/2606.16074.pdf) is arXiv:2606.16074v1, 15 June 2026, with journal production placeholders. Section and equation numbers below follow that text.

Official repository [data-mining-lab-yale/pvminerllm2](https://github.com/data-mining-lab-yale/pvminerllm2), local HEAD verified as `4359f37e740a7369576ae7f10bda341763a984ca`. Paths below are relative to the read-only checkout.

| Paper | Implementation at this revision |
| --- | --- |
| §§2.2, 3.1, Eq. 2, Fig. 2 and Table 2 | English messages from portals, surveys and interviews. Each output is a set of hierarchical Code/Sub-code pairs with verbatim supporting spans. The study uses 1,137 messages, 8 Codes and 33 Sub-codes. See `pv_utils.py:53–141` for parsing, `prepare_preference_data.py:190–194` for pair validity and `infer_vllm_and_confusion.py:41–112` for canonicalization. Relaxed evaluation does not itself enforce exact copying. |
| §§2.1, 3.2, Eqs. 1, 3–6 | `train_preference.py:133–465` masks prompts and weights answer values and differences. Lines 468–532 and 558–608 compute shifted token likelihoods, compare chosen and rejected outputs with the adapter on and off, and apply the negative log sigmoid to the scaled difference of margins. Code uses normalized averages and initializes nonmasked tokens to weight one, whereas Eqs. 3–4 specify a sum and zero scaffold weight. |
| §3.3, Eqs. 7–8 | `train_preference.py:610–619` adds weighted chosen-token negative log likelihood below the confidence gate. Code compares log probability with log(0.66), clamping the denominator to at least one. Eq. 7 prints a direct comparison with gamma. |
| §3.4, Eqs. 9–10 | The paper weights examples by their rarest Code and discusses effective-number smoothing. `train_preference.py:603–619` combines batch means with a barrier coefficient. This reduction contains no explicit per-example inverse-frequency factor. |
| §3.5, Fig. 1 | `infer_vllm_and_confusion.py:113–203` computes error edges and runs SFT decoding. `prepare_preference_data.py:41–95,215–553,576–689` weights confusions, substitutes labels, removes or adds annotations, and filters identical pairs. Perturbations depend on empirical model errors. |
| §§4.1, 4.1.2 | `pipeline_from_confusion_to_eval_all.sh:46–56,89–94,139–193` selects local models and runs inference, pair construction, adapter training, merge and evaluation. See `train_preference.py:44–81,686–736`, `pv_model_compat.py:61–73`, `merge_lora.py:19–22` and `evaluate_pv.py:70–114`. Paper reports three epochs of 4-bit QLoRA on two H200s, semantic weights (2, 3, 1.5), difference factor 2 and beta 0.85. Trainer defaults are (1.1, 1.2, 1.1), 1.2 and 0.5 respectively. |
| §4.1.1, Eqs. 11–13, §§4.2–4.5, Tables 3–7, §5 | `evaluate_pv.py:43–114` and `pv_utils.py:142–235,263–321` cover generation or saved-output scoring, micro precision, recall and F1 for labels and relaxed span matching. Code greedily matches once by containment or token Jaccard ≥0.6, while the paper says >0.6. The paper compares greedy extraction at 1.5B, 3B, 8B and 70B, reports three-run variability, and tests preference variants, component ablations and rare-class regressions. Closely related labels can overcorrect, including provider care coordination. No physiological safety controller is specified. |

## Fit decision

The pipeline skips missing local SFT checkpoints. Neither those checkpoints nor the annotated dataset are bundled. The README links externally hosted preference-optimized models and explicitly excludes the dataset. The shared model tree had no PVminer-named entry at inspection.

For one GPU, `train_preference.py:710–717` maps the decoder to device 0 and requests BF16. The loader forwards these arguments without enabling the paper's 4-bit quantization. Even the nominal 1.5B model requires approximately 1.5 × 10⁹ × 2 / 2³⁰ = 2.79 GiB just for weights, before activations or adapter training. This exceeds the 2 GiB GPU ceiling and requires a prohibited multi-GB foundation checkpoint. This is a static estimate, not a measured peak. The adapter-off reference reuses the base weights.

Synthetic messages cannot supply the missing trained reference. Replaying predictions, mutating triples or evaluating mock logits alone would remove the learned extraction and feedback loop. Stage 0 therefore ends in SKIP_NON_FIT. No weights were downloaded and no Docker run was attempted.
