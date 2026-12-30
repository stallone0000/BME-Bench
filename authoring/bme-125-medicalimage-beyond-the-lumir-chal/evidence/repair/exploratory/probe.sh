set -eu
id=bme-125-medicalimage-beyond-the-lumir-chal
t=$(realpath ../../tasks/$id)
docker run --rm --network none --memory=3g --memory-swap=3g --cpus=2 -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$PWD/evidence/repair:/devtest:ro" bmebench-a-$id:dev bash -ec '
bash /solution/solve.sh
sed s/351722/873491/ /tests/anatomy.py > anatomy.py
sed -i "$1" optimize.py
PYTHONPATH=/workspace:/tests python3 /devtest/probe.py' _ "$1"
