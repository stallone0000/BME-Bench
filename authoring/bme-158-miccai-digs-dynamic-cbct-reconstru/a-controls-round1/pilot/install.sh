set -eu
bash /control/double.sh
sed -i 's/bs = 2$/bs = 3/; /ptr = (ptr + 1) % nt/a\            if ptr == 0:\n                order = torch.randperm(nt, generator=gen, device=dev).tolist()' cbct4d/reconstruct.py
