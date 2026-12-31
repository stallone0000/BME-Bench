cd "$1/environment"
for f in *.py; do
 mode=fixed
 case "$f" in model.py|guidance_extrapolation.py) mode=edit;; esac
 echo "$mode $(sha256sum "$f")"
done > ../tests/manifest
