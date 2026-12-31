set -e
for c in "1 .7 .7 .04 .001" ".94 .78 .32 .05 .0015" ".90 .7 .24 .06 .002" ".98 .75 .26 .04 .001" ".95 .73 .27 .07 .003"; do
 read w s l j b <<< "$c"; echo "$c"; sed "s/\.85\*np.exp(-d2\/.62) + .15\*np.exp(-d2\/.24)/$w*np.exp(-d2\/$s) + (1-$w)*np.exp(-d2\/$l)/;s/\.006\*time)/$b*time + $j*np.outer(late,late))/; /rate -=/a\    late = np.exp(-.5*((i-15)\/2.3)**2)" init.py > alt.py
 ./quick alt.py 2 371 |tail -1
done
