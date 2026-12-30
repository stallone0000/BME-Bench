set -eu
id=bme-102-miccai-fusion-e2pulse-a-multimodal
b=$PWD/authoring/$id/b-controls
docker build -qt blind102 tasks/$id/environment
for mode in nop standalone-bypass static strong multiscale; do
mkdir -p "$b/$mode"
docker run --rm --network none --memory 3g --cpus 2 -v "$b:/private:ro" -v "$PWD/tasks/$id/tests:/hidden:ro" -v "$b/$mode:/logs/verifier" blind102 bash -ec 'python3 /private/control.py "$1"; cp -r /hidden /tests; bash /tests/test.sh' _ "$mode"
done
