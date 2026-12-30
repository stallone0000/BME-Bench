set -eu
cp /solution/fit.py panel/external.py
sed 's/from panel.ot import/from panel.external import/' run.py > standalone.py
