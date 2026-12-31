# Reproducing the local checks

From this private directory run the following on the shared ARM64 host. The image starts from the prefetched base. Use only one replay at a time because the containers have fixed names. The script replaces logs in evidence/, so preserve the original logs separately if needed.

```bash
set -eu
a=$PWD
id=$(basename "$a")
t=$(realpath "../../tasks/$id")
tag=bmebench-a-$id:dev
docker build -t "$tag" "$t/environment"
trap 'docker rmi -f "$tag" || true' EXIT
./check.sh nop standalone_bypass decoupled_or_static strong_competent_baseline
./check.sh dev1 dev2 fresh1 fresh2 blind1 blind2 unseen1 unseen2
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory 3g --name sql-371-geom -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/validate.py:/validate.py:ro" -e PYTHONPATH=/tests:/solution:/workspace "$tag" python3 -B /validate.py | tee evidence/geometry.log
python3 audit.py
python3 report.py
```

The measured image ID was sha256:7ec1c7af77634341b4219490db7a8fc4d25d4726a9af85f2bc6d4fe890c2f92e on linux/arm64. The original container evidence is grouped by suite and repetition. In calibration/ the pilot is the slower initial solve with multi-threaded small dense algebra. The final two development runs use the optimized reference. The prototype files are development artifacts and are unused by the benchmark.
