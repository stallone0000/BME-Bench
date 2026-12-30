# Recovered Round 0 submission

The trial was `bme-158-miccai-digs-dynamic-cbct__iRdJbTV`. The artifacts archive contained no source files. The rollout contains two workspace file writes and 15 patch blocks across 13 additional tool inputs. The render-query changes cancel. The executable changes are the three modules at the top of this directory's `cbct4d/`. No adaptation for new measurements, timeouts or interfaces was applied. The original verifier receipt is in `archived_results.json`.

From repository root, the following commands reproduce and verify the recovered files.

```bash
id=bme-158-miccai-digs-dynamic-cbct-reconstru
w=authoring/$id/a-controls/r0_winner
log=$(echo synth/harbor-jobs/bme-sol-bme-158-miccai-digs-dyna-r0-a1-1798602473/*__iRdJbTV/agent/sessions/2026/12/30/*.jsonl)
echo "92d1ea9145cadb231be7a0ba2d51a0c787c64f0da665acd0a7de50dffbae8a5b  $log" | sha256sum -c -
python3 "$w/recover.py" "easy-pool/${id}__round-0" "$log"
(cd "$w" && sha256sum -c SHA256SUMS)
```

`install.sh` copies the recovered modules over the starter. The live interface is left untouched. The verifier continues to fit and score the Gaussian model even when the live interface is unavailable. See `dev/results.json` for independent image, motion, Jacobian and held-out ray errors.
