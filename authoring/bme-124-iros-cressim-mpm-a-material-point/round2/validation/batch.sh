set -eu
cd /workspace
lo=$1
hi=$((lo+24))
python3 /study/generate.py $lo $hi >/study/gen$lo.log
python3 /study/qualify.py $lo $hi >/study/clean_$lo.log
python3 /study/rig_batch.py clean_$lo.log 0 24 >/study/rig$lo.log
