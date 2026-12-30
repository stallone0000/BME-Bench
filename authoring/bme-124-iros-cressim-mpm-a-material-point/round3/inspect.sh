for f in "$@"; do if [ -s "$f" ]; then python3 stats.py "$f"; fi; done
