## Interpretation and reproduction

The strongest baseline fails specifically on S in all four groups and pooled. Its smaller pooled missed-occupancy and volume losses than the reference illustrate why an improvement in those axes alone is insufficient. No claim is made that this rules out a better solver. No new frontier-agent trial was run by Role A.

From the private authoring directory, use the ARM64 base image and the commands below. The wrapper uses automatic removal, a unique sql-prefixed name, an exit trap, no network, a 4 GiB container and two CPUs with all four thread caps set to two. `r1/check.sh` independently checks all limits, strict pooling, shift direction, support and grading boundaries. `r1/freeze.txt` records build and verifier inputs. Earlier logs and files outside `r1/` describing Round 0 are historical.

```bash
id=bme-297-miccai-pulmonary-embolism-risk-str
docker build -t bmebench-a-$id:r1 ../../tasks/$id/environment
r1/check.sh
bash r1/check-replay.sh
r1/run.sh r0_winner archive
r1/run.sh oracle release dev6
r1/run.sh oracle release repeat6
for seed in 8726101 8726102 8726103 8726104; do
    r1/run.sh oracle "$seed" "shard-$seed"
done
r1/run.sh r0_winner release winner6
r1/run.sh strong_competent_baseline release strong6
for control in decoupled_or_static standalone_bypass nop; do
    r1/run.sh "$control" release "${control}6"
done
python3 r1/prove.py
python3 r1/finish.py
docker rmi -f bmebench-a-$id:r1 || true
```
