import sys, time

sys.path[:0] = ["/workspace", "/tests"]
from hidden_physics import *
from dense_reference import solve_dense_reference
from flow import VolumeFlow

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.set_grad_enabled(False)
start = time.time()
for seed in map(int, sys.argv[2:]):
    for k, name in enumerate(REGIMES):
        sub = seed % 2
        gen = torch.Generator().manual_seed(seed + k * 10000)
        P, truth = build_phantom_and_truth(STUDY_SHAPES[name][sub], name, sub, gen)
        p = haar_dwt_3d(P)
        z = torch.randn(p.shape, generator=gen)
        sigma = build_sigma(p.shape, name, gen)
        a = b = p
        ha = hb = torch.zeros_like(p)
        for stage in range(3):
            ac, obs, mat = scan(truth, STUDY_QUADRANTS[name][sub][: stage + 1], sub)

            def make(c, h):
                return HiddenPreviewField(
                    z, c, sigma, ac, obs, name, stage, seed + 100000 + k * 10000 + stage, mat, h
                )

            f = make(a, ha)
            if sys.argv[1] == "refine":
                out = solve_dense_reference(f)
                tar = solve_dense_reference(make(b, hb), 2)
            else:
                out = VolumeFlow().sample(f, z, haar_idwt_3d(a), sigma, 32)
                tar = solve_dense_reference(make(b, hb))
            ok, d = check_commit_constraints(f, *out)
            assert ok, d
            print(
                seed,
                name,
                stage,
                *["%.7g" % x for x in compute_preview_metrics(P, f, *out, *tar)],
                round(time.time() - start, 2),
                flush=True,
            )
            ha, hb = out[2], tar[2]
            a = p + 0.8 * (1 - ha) * (haar_dwt_3d(out[1]) - p)
            b = p + 0.8 * (1 - hb) * (haar_dwt_3d(tar[1]) - p)
