docker run --rm --network none --cpus 2 --memory 3g -v "$t/tests:/tests:ro" -v "$a/r4/floor.py:/floor.py:ro" "$img" python3 /floor.py "$@"
