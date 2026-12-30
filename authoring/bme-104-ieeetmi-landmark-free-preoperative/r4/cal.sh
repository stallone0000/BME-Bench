docker run --rm --network none --cpus 2 --memory 3g -v "$t/tests:/tests:ro" -v "$a/r4/cal.py:/cal.py:ro" "$img" python3 /cal.py "$@"
