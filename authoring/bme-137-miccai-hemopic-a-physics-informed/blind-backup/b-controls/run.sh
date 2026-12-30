set -eu
cd "$(dirname "$0")"
id=bme-137-miccai-hemopic-a-physics-informed
task=$(realpath ../../../tasks/$id)
docker build -t bmebench-b-$id:verify "$task/environment"
for name in "$@"; do
 mkdir -p "$name/logs"
 args=()
 if [[ $name != nop ]]; then args=(-v "$PWD/$name:/workspace/core:ro"); fi
 docker run --rm --network none --cpus 2 --memory 3g -v "$task/tests:/hidden:ro" -v "$PWD/$name/logs:/logs/verifier" "${args[@]}" bmebench-b-$id:verify bash -c 'cp -r /hidden /tests && /tests/test.sh' > "$name/run.log" 2>&1
 cat "$name/logs/reward.txt"
done
