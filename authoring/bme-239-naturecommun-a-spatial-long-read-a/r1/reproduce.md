From the benchmark root, set `id=bme-239-naturecommun-a-spatial-long-read-a`, build with `docker build -t bmebench-a-$id:r1 tasks/$id/environment`, then change to `authoring/$id/r1`. Use fresh output directories.

```bash
./run.sh oracle check_dev
./run.sh oracle check_validation 0 "$PWD/validation/tests"
for name in r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop
do
    ./run.sh "$name" "check_$name"
done
python3 -B check.py
python3 -B replay_check.py
./scan.sh
docker rmi -f bmebench-a-$id:r1 || true
```

The evidence under r1/ contains logs and machine-readable case reports for every release run. The seed-specific verifier copy stays private. The result is a Role A verification. Independent review and a new frontier solver attempt remain unmeasured.
