set -eu
sed -i '/TODO/r /work/transfer' poly_utils.h
case "$1" in
static) cp /work/static estimate.py;;
*) cat /work/common.py "/work/$1" > estimate.py;;
esac
PYTHONPATH=/opt/fixed python3 -B /tests/bench.py
