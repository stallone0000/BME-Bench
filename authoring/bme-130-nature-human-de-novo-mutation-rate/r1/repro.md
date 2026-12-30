## Independent checks and reproduction

The private check in r1/check.py computes single-length probabilities directly and enumerates whole phase histories on two-child four-row cases. It uses a dense 64 by 64 transition for canonical and descendant transmissions, with explicit assignment sums and no installed factorization. The cases include crossing spans, an end reused as a start, unequal initial reversal priors and uncallable rows. The largest absolute difference across all three outputs was below 1.6 × 10⁻¹⁵. The companion r1/negative.py checks the 720 development inputs, the tie and exact threshold scoring fixture, interval feasibility and seven malformed predictions. See r1/check.log.

Run these commands at repository root to rebuild, replay and verify the receipts. All Docker executions use automatic removal. The private runner changes only the seed in a temporary copy of the validation generator. The original test tree is unchanged. The task files, public inputs and all control code are frozen by the manifests in r1. The image workspace was checked in r1/image.log. The final verifier is based on the existing independent grader with updated model, limits and scoring. Round 0 B and C records are historical. Round 1 still needs independent review.

```bash
id=bme-130-nature-human-de-novo-mutation-rate
r=authoring/$id/r1
python3 "$r/recover.py"
"$r/start.sh"
"$r/controls.sh"
"$r/repeat.sh"
docker rmi -f "bmebench-a-$id:r1" || true
```
