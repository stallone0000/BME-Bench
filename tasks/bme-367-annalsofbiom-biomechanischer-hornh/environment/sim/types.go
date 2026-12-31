package sim

import "bench/cornea"

type Batch struct {
	Config   cornea.Config
	Pressure []float64
	Force    [][]float64
	Samples  []Sample
}
type Sample struct {
	X, Y  float64
	Depth [][]float64
}
type Estimate struct {
	T                           []float64
	Local, Membrane, Fast, Slow float64
	EHZ, CIT                    float64
}
