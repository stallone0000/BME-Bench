set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
a=$(dirname "$here")
idb=$(basename "$a")
t=$(cd "$a/../../tasks/$idb" && pwd)
img=bmebench-a-$idb:dev
run_container(){
    docker run --rm --cpus=2 --memory=3g --memory-swap=3g --network none "$@"
}
