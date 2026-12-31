import before, phantom_gen, numpy as np, time

for i in range(16):
    for j in range(2):
        start = time.monotonic()
        old = before.generate_exam(i, j)
        mid = time.monotonic()
        new = phantom_gen.generate_exam(i, j)
        print(i, j, round(mid - start, 2), round(time.monotonic() - mid, 2))
        for x, y in zip(old, new):
            np.testing.assert_array_equal(x, y)
print("All 32 exams identical")
