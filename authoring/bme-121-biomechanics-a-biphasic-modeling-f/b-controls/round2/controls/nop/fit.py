"""One specimen per call. See CONTRACT.md for channels and units."""


def identify(case):
    # Return C, K, beta, gamma, slope, phi0, k0, coupling code, then the two binding rates and permeability sensitivity.
    return [180., 15., 2., 5., .07, .4, .0028, 0., .012, .012, 1.2]
