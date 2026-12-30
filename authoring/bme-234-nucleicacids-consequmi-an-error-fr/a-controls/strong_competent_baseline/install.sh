set -eu
cp -r /solution /tmp/baseline
cd /tmp/baseline
sed -i '/    void run(/e cat /controls/strong_competent_baseline/descent.inc
s/walk(steps,1.2,r);/descent();/' search.cpp
sed -i 's/ptr(ids),14,42000/ptr(ids),96,30000/' engine.py
sed -i "s/1.,.90,1.,1.33/1.,1.,1.,1./" engine.py
grep -Fq "            descent();" search.cpp
bash solve.sh
