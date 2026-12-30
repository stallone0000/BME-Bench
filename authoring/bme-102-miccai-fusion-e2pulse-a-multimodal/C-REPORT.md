# Role C independent audit · 2026-12-30

**ready_for_luna · 100/100 · No outstanding defects.** The repaired nop run resolves the previous early exit. I inspected the saved Harbor jobs without rerunning them.

## 1. Paper and source integration · 20/20

- The seed gives 2026. The linked PDF parses as 10 pages and the 26,212-character text identifies the 14 June 2026 preprint. The official readme identifies the same paper and venue. The clean checkout matches the seed origin and HEAD ce3aebed47decb28d6bdec6954ab32e3a0c0ee9c.
- PROVENANCE.md connects §2.1 and Fig. 1 to FusionDataset, §2.2 feature concatenation, channel and self-attention and reconstruction to FusionGenerator.forward, and §3 to the training and evaluation files. §4 motivates the added registration problem.
- I reconstructed the generator prefix from the checkout in memory using the documented import removals and eightfold channel reduction. It matched the shipped source byte for byte. The parameter digest matches provenance and all five decoder manifest entries passed. The grader independently loads the frozen model, normalizes paired windows, executes both encoder branches and the attention decoder, and overlap-adds the output for scoring.

## 2. Anonymity and metadata · 20/20

- Scanned instruction.md and the entire environment including binary weights for title, author, venue, repository, preprint and DOI identifiers. No matches. No task-root README exists. The full task tree was clean for all listed usernames, host, group, shared path and mirrors.
- task.toml specifies BME-Bench and has no verifier environment override.

## 3. Engineering and resources · 20/20

- The task uses simulated wrist event counts and facial optical signals with spatial mixing, motion, missing data and drifting clocks. It requires estimating synchronous traces and preserving beat morphology through actual neural inference. The oracle installs spatial and temporal estimation code in the two hooks and reads no verifier assets. The public contract specifies the forward model and grading without giving an inverse algorithm.
- Docker inspection confirmed arm64 and inherited root on bmebench-base-imaging-gpu:arm64. Execution uses CPU only, so no GPU compose file or VRAM is needed. Networking is disabled. Inputs have fixed seeds, inference uses fixed weights and single-thread settings, and exact replay passed.
- The 4096 MB Harbor allocation is distinct from the 3 GiB worker budget. The verifier samples process-group RSS every 40 ms. Native oracle worker peak was 588.42 MiB. The two saved offline oracle cgroup logs show at most 759,496,704 bytes under a 2800 MiB cap. The 570 s worker deadline within 600 s leaves ample room for the roughly 6.3 s oracle verification. No timing-based quality score.

## 4. Fairness and discrimination · 20/20

The public interface covers protected operations, vector shapes, finite real values, clock units, replay and resource limits. All six pooled and regime limits and the three record bounds match the verifier. I recomputed all 78 means from the oracle records to within 1e-12. Minimum mean headroom was 21.31% for mixed spectrum. Worst amplitude was 2.472497 against 3.10 (20.24% spare), slew 0.519353 against 0.71, and peak-count difference zero.

Three ground-truth checks against CONTRACT.md follow.

1. acquire.py evaluates the positive facial shift at even wrist indices with five knots from 0 to 958 and constant endpoint extension. Registration MAE converts sample intervals to ms by multiplying by 1000/60.
2. metrics.py smooths with Savitzky–Golay (11, 3), detects peaks before trimming to [30, N−30), caps distances at 18 and multiplies the sum of directional means by 1000/120. Empty predictions cost 300 ms.
3. Rebound uses the first maximum of the unsmoothed target contrast over b+5 through b+16, then absolute residual contrast at that same index with neighbors three samples away.

I checked b-controls implementations and saved results. Standalone bypass scored 0.0 (1/140). The robust spatial regression, bounded clock fit and iterative sparse reconstruction control scored 0.0 (121/140), failing seven regimes. The archived multiscale winner scored 0.0 (125/140), failing alternans, clock reversal, wrist motion, cheek motion and mixed. Both competent controls returned all records and passed replay. Hidden physiology and corruption vary across records and cannot be certified by solving a public optimality condition.

## 5. Native Harbor receipts · 20/20

Verified Harbor 0.28.0 in the environment used by b-controls/harbor.sh. All six frozen verifier hashes passed. Both task locks report sha256:13b495ccdc0e5bad903e50779c301f15c45d97400817fa54ff0c4f0d6f93f623. Inspected job and trial result.json, verifier/reward.txt and verifier/results.json under synth/b-verify-jobs/bme-102-miccai-fusion-e2pulse-a-multimodal-{oracle,nop}.

| Trial | Reward | Trial exception_info | Job errors | Records attempted | Replay attempted | Passed |
|---|---:|---|---:|---:|---|---:|
| oracle W5kKSNL | 1.0 | null | 0 | 60 | yes | 140/140 |
| nop k445bYj | 0.0 | null | 0 | 60 | yes | 1/140 |

The repaired worker emits one frame per attempt. Nop reached every regime and replay seed 27517. All 60 stub failures and replay failed explicitly, and all 78 affected means were unavailable and failed. Only protected sources passed. Oracle had no missing predictions and passed all checks.
