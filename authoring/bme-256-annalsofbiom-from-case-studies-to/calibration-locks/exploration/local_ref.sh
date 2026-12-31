cd "$(dirname "$0")"
sed "/^def reconstruct/,$ d" ../../tasks/$(basename "$PWD")/environment/utils_registered.py > utils_registered.py
cat robust.py ref.py >> utils_registered.py
bash local.sh "$@"
