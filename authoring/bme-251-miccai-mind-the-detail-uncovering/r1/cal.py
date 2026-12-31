import sys, time, json

sys.path[:0] = ["/workspace", "/tests"]
from suite_gen import *
from engine import reconstruct

torch.set_num_threads(1)
t = time.time()
for seed in sys.argv[1:]:
    for case in generate_main_suite(int(seed)) + generate_boundary_cases():
        uv = reconstruct(*(case[k] for k in ["prior", "kspace", "maps", "mask", "boxes"]))
        sc = score_slice_double(uv, case)
        print(json.dumps([seed, case["slice_id"], sc, round(time.time() - t, 3)]), flush=True)
