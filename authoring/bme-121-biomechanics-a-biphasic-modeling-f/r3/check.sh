set -eu
id=${PWD##*/}
t=$(realpath ../../tasks/$id)
docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g -v "$t/tests:/suite:ro" -v "$t/solution:/solution:ro" -v "$PWD/r3:/out" bmebench-a-$id:dev bash -ec '
bash /solution/solve.sh
if ! test -f /out/libwall.so; then ./build.sh; cp libwall.so /out; else cp /out/libwall.so .; fi
sed -i "/material=np.r_/i\    print(\"clock\",ans.cost,ans.x[:7])" fit.py
sed -i "/^    delay,keep,w=optimum/a\    print(\"detector\",best,optimum)" fit.py
PYTHONPATH=.:/suite python3 -u /out/check.py "$@"' -- "$@"
