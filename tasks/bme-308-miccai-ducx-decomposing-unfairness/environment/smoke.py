import numpy as np
from trajectory import question_features
from fairness_posthoc import link, run_single

def main():
    e, f = question_features([dict(type="ai", tool_calls=[dict(name="classifier")]),
                              dict(type="ai", content="May represent fluid.")])
    z = np.zeros
    d = dict(archive=z((1, 2, 20, 20), "f"), preview=z((1, 2, 20, 20), "f"),
             group=np.array([[[1, 0], [0, 1]]], dtype="i1"),
             answer=z((1, 2, 5), "i1"), prediction=z((1, 2, 5), "i1"),
             edges=np.tile(e, (1, 2, 5, 1, 1)),
             words=np.tile(np.array(f, dtype="i2"), (1, 2, 5, 1)))
    p = link(d, d)
    assert p.shape == (1, 2, 2)
    out = run_single(d, p)
    for key, shape in dict(outcome=(1, 2), exposure=(1, 2, 6),
                           routing=(1, 2, 7, 6), language=(1, 2, 2)).items():
        assert out[key].shape == shape
    print("interface OK")

if __name__ == "__main__":
    main()
