set -e
bash gen.sh "$1" "$2"
cp final/{grade.py,fixed.sha256} "$1"
bash run.sh "$1" oracle pilot &
bash run.sh "$1" joint pilot &
wait
