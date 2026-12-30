
## Reproduction

From this private authoring directory on the ARM64 host, use new run suffixes to preserve the recorded results.

```bash
id=bme-123-ieeetmc-radarode-an-ode-embedded-d
tag=bmebench-a-$id:dev
sha256sum -c round2/freeze.sha256
docker build --network none -t "$tag" "../../tasks/$id/environment"
for suite in dev fresh; do
    bash run.sh oracle "$suite" repeat1
    bash run.sh oracle "$suite" repeat2
done
for c in nop standalone_bypass decoupled_or_static strong_competent_baseline; do
    bash run.sh "$c" dev repeat
done
docker rmi -f "$tag"
```

The replay scripts mount the selected solution and the grader read-only and record logs under round2. The fresh mount replaces only signals.py. The original B verification assets remain unchanged.
