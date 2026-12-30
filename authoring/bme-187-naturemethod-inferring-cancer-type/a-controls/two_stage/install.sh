#!/bin/bash
# Optimize all prefixes through the second test, forecasting the second result.
set -eu
bash /solution/solve.sh
sed -i 's/t==5:return/t==2:return/;s/1\/(6\*2\*\*t)/1\/(3*2**t)/;s/(P<1\/12)\&(P>1\/192)/(P<1\/3)\&(P>1\/12)/;s/192\*P\[nodes\]/12*P[nodes]/;s/coeff=2\*/coeff=3.*/;s/\.15\*\*2/.18**2/' v_optimizer.py
