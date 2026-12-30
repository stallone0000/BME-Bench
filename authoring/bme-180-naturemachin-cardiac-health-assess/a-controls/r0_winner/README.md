# Archived control

The source came from the winning trial in `synth/harbor-jobs/bme-sol-bme-180-naturemachin-car-r0-a1-1798610271/bme-180-naturemachin-cardiac-hea__dcmqSp7`. The artifact manifest contained no final working tree. The recorded code-writing shell fragments appear in `edits.sh` in their original order. Record numbers are zero-based JSONL indices. Scratch copies, inspections and invocations of temporary tests have been omitted. The 588-line count printed after record 230 increases to 589 with the extra iteration-count line in record 271.

To reproduce from the task root, set ROOT to the benchmark root and D to this directory. Run the following in a scratch directory.

```bash
mkdir network
cp "$ROOT"/easy-pool/bme-180-naturemachin-cardiac-health-assess__round-0/environment/network/model.py network/
bash -e "$D/edits.sh"
sha256sum -c "$D/SHA256SUMS"
```

The control installer directly copies both recovered files. No new wrapper changes its call granularity, parameters, output or state. The same files passed all 95 archived tests, with exact equality on all 60 regime scores and 5 pooled scores versus the winning trial JSON. See `../../round1/r0-reproduction.log` and `../../round1/r0-match.log`. The full new trial is `../../round1/r0_winner.log`.
