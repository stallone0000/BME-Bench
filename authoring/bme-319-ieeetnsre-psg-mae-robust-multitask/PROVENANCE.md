# Private grounding

Yifei Wang, Qi Liu, Fuli Min and Honghao Wang, “PSG-MAE: Robust Multitask Sleep Event Monitoring Using Multichannel PSG Reconstruction and Inter-Channel Contrastive Learning,” IEEE Transactions on Neural Systems and Rehabilitation Engineering (IEEE TNSRE), 2025. DOI 10.1109/tnsre.2025.3645353 (venue, year and DOI as supplied in the seed). Read the prefetched eleven-page full text, arXiv:2504.13229v1, 17 April 2025, https://arxiv.org/pdf/2504.13229.pdf . Numbering below follows that version.

Official release https://github.com/yfw-scut/psg-mae at git HEAD babb9652db490cdc2d6416e9dd84cb752776398b verified in the read-only checkout. The three symlinks here point at the shared originals. No patient data, weights, notebooks or training scripts distributed. No license file or source notice in these modules at this revision.

## Crosswalk

Paths below are relative to upstream-repo/PSG_MAE.

| Paper | Implementation and scope |
| --- | --- |
| I, III.A–B, Fig. 2, (1)–(3), IV.B Table I | data/PSG_dataset.py generate_masks, pre-train.py collate_fn, model/utils.py train_one_epoch. The upstream first mask retains three leads, second two. The task uses the actual per-patch randperm generator, conditioned on coverage, with bank-specific interference before masking. |
| III.B shared representation and reconstruction, Fig. 2 | model/PSG_Encoder.py PSG_Encoder.forward unfolds ten independent 300-sample patches per view, flattens and restores the time order. Original Conv1DBlock and Transformer_Block operate inside patches. The task opens this bottleneck to a joint estimator with both masked views and pickup monitors. model/PSG_Decoder.py PSG_Decoder and MLPDecoder still perform patch splitting, two axis projections and concatenation. Fixed synthesis replaces learned weights, with 240 coefficients and five features instead of 50 and 256. |
| III.B (4)–(8), IV.C (16), V.A Fig. 4 and Table II | model/losses.py sim_loss, loss_recon_val and model/utils.py validation. The code weights MSE and cosine differently and measures whole-channel cosines, unlike the typeset patch average. Use the implementation on each masked reconstruction against corresponding clean support, and channel MSE on their sum. |
| III.C (9)–(12), V.C | model/losses.py loss_cont and triplet_loss_batched, model/utils.py train_one_epoch. Same-time complementary positive, nine within-view off-time negatives, Euclidean distance. Code hinges each negative before averaging, unlike (10). Expose intermediate hinges to measure absolute distortion against the clean field. This avoids rewarding contrast collapse. |
| III.D Fig. 3, (13)–(14), IV.B–C (17)–(20), V.B Tables III–IV | model/Classification_Head.py, train_staging.py, train_apnea.py, fine_tuning_staging.py and fine_tuning_apnea.py. The heads use parallel kernels 3/5/7, pooling and weighted CE with five or two logits. Downstream experiments motivate preserving spindle, eye, muscle and attenuated breath morphology. No downstream diagnosis or classification target is substituted here. |
| IV.A–B (15), V–VI | Root preprocessing notebooks, data/PSG_dataset.py HDF5 epoch reader. Use five 100 Hz leads, 30 s, median and population SD per clean trace. Replace subject splits and pretraining on 2,200 nights with independent synthetic epochs. The upstream clinical cohort required ethics approval. No treatment rule or clinical safety threshold is specified by this paper. |

This is an extension of the reconstruction experiment to inference with unknown pickup, not a replication of training or of the reported clinical metrics. In particular, the interference model, sensor references, fixed compression, hard limits and stress distributions are benchmark design choices. The upstream code and paper's paired losses are used at runtime. The repository can execute this path entirely on CPU.
