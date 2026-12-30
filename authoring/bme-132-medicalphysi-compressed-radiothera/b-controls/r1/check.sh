docker run --rm -v "$PWD/$t/tests:/tests:ro" -v "$PWD/$b:/b:ro" bmebench-b-$id:verify env PYTHONPATH=/workspace:/tests python3 /b/check.py
