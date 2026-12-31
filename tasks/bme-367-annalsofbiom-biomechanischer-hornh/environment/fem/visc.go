// Copyright 2026. All rights reserved. Research and education only.
package fem

import "math"

func (md *Model) memStress(t int, C00, C01, C11 float64) (S00, S01, S11 float64) {
	e := &md.El[t]
	det := C00*C11 - C01*C01
	if det <= 1e-12 {
		det = 1e-12
	}
	ci00, ci01, ci11 := C11/det, -C01/det, C00/det
	S00 = e.Mm * (1 - ci00/det)
	S01 = e.Mm * (-ci01 / det)
	S11 = e.Mm * (1 - ci11/det)
	for q := 0; q < 3; q++ {
		w := e.FibW[q]
		if w == 0 {
			continue
		}
		ax, ay := e.Fib[q][0], e.Fib[q][1]
		E := ax*ax*C00 + 2*ax*ay*C01 + ay*ay*C11 - 1
		s := 2 * e.K1m * w * fiberStress(E, md.K2)
		S00 += s * ax * ax
		S01 += s * ax * ay
		S11 += s * ay * ay
	}
	return
}

func (md *Model) viscCoef() (a, b float64) {
	if !(md.Dyn || md.ViscQS) || md.ViscBeta <= 0 || md.ViscTau <= 0 || md.viscQ == nil {
		return 0, 0
	}
	xi := -md.DynDt / (2 * md.ViscTau)
	return md.ViscBeta * math.Exp(xi), math.Exp(2 * xi)
}

func (md *Model) elastic(x []Vec) ([][3]float64, []float64) {
	S := make([][3]float64, len(md.M.Tris))
	for t, tr := range md.M.Tris {
		e := &md.El[t]
		d1, d2 := sub(x[tr[1]], x[tr[0]]), sub(x[tr[2]], x[tr[0]])
		F0 := add(scale(d1, e.DmInv[0]), scale(d2, e.DmInv[2]))
		F1 := add(scale(d1, e.DmInv[1]), scale(d2, e.DmInv[3]))
		a, b, c := md.memStress(t, dot(F0, F0), dot(F0, F1), dot(F1, F1))
		S[t] = [3]float64{a, b, c}
	}
	M := make([]float64, len(md.M.Hinges))
	for h, hg := range md.M.Hinges {
		if md.HK[h] == 0 {
			continue
		}
		th := dihedral(x[hg.O0], x[hg.O1], x[hg.E0], x[hg.E1])
		M[h] = 2 * md.HK[h] * (th - md.Theta0[h])
	}
	return S, M
}

func (md *Model) ViscInit(x []Vec) {
	md.viscS, md.viscMh = md.elastic(x)
	md.viscQ = make([][3]float64, len(md.M.Tris))
	md.viscQh = make([]float64, len(md.M.Hinges))
}

func (md *Model) ViscCommit(x []Vec) {
	a, b := md.viscCoef()
	if a == 0 {
		return
	}
	S, M := md.elastic(x)
	for t := range S {
		for k := 0; k < 3; k++ {
			md.viscQ[t][k] = b*md.viscQ[t][k] + a*(S[t][k]-md.viscS[t][k])
		}
	}
	for h := range M {
		md.viscQh[h] = b*md.viscQh[h] + a*(M[h]-md.viscMh[h])
	}
	md.viscS, md.viscMh = S, M
}

func (md *Model) ViscStressRatio() float64 {
	var q, s float64
	for t := range md.viscQ {
		for k := 0; k < 3; k++ {
			q += math.Abs(md.viscQ[t][k])
			s += math.Abs(md.viscS[t][k])
		}
	}
	if s == 0 {
		return 0
	}
	return q / s
}
