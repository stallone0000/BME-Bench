set -eu
a=$PWD
id=$(basename "$a")
t=$(cd "../../tasks/$id" && pwd)
docker run --rm --network none --memory=2800m -v "$t/tests:/checks:ro" -v "$t/solution:/solution:ro" -v "$a/round2/original.cpp:/solution/identify.cpp:ro" -v "$a/round2:/study" bmebench-a-$id:dev bash /study/$1.sh | tee round2/$1.log
