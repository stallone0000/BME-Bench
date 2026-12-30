cd "$(dirname "$0")"
docker exec "$1" sh -c 'cat /tmp/tmp.*/cases' | python3 summary.py current
