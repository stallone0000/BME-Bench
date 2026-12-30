set -eu
bash gen.sh "$1" "$2"
bash run.sh "$1" oracle pilot &
bash run.sh "$1" adapted pilot &
wait
