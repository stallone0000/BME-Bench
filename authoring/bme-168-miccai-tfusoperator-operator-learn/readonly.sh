docker run --rm --network none --memory 2800m --memory-swap 2800m --cpus 2 -v "$T/tests:/tests:ro" -v "$T/solution:/solution:ro" "$IMG" bash -ec '
/solution/solve.sh
python3 smoke.py
time /tests/test.sh
cat /logs/verifier/reward.txt
cat /sys/fs/cgroup/memory.peak'
