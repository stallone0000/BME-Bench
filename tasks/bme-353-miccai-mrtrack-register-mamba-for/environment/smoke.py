"""Small interface check. No performance tests."""
import numpy as np
from model_builder import ModelBuilder
from transhead import Front


def main():
    tracker = ModelBuilder(np.array([[19.6,4.2]]))
    front = Front()
    for i in range(3):
        image = np.full((1,24,112),60,np.uint8)
        image[0,12,56+i] = 240
        search,template = front.forward(image)
        evidence = tracker.head.forward(search,template)
        out = np.asarray(tracker.track(evidence), dtype=np.float64)
        assert out.shape == (1,4) and np.isfinite(out).all()
    print("Interface OK")


if __name__ == '__main__':
    main()
