docker run --rm --network none --cpus 2 --memory 3g -v "$t/tests:/tests:ro" -v "$a:/audit:ro" -e PYTHONPATH=/tests bmebench-a-$id:dev python3 /audit/probe.py
