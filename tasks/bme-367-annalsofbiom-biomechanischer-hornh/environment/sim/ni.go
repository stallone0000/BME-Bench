// Copyright 2026. All rights reserved. Research and education only.
package sim

import (
	"math"

	"bench/cornea"
	"bench/fem"
)

var (
	NIEflat    = 32.65
	NIEflatCIT = 38.16
	NIELoc     = 13.01
	NIgLoc     = 2.232
	NITauLoc   = 14.98
	NIa        = 781.5
	NIb        = 0.5273
	NIgMem     = 1.193
	NITauMem   = 91.2
	NIgamma    = 0.01918
	NIRadiusMm = 0.5
	NIRateNs   = 300e-6 / 60
	NIDepthMm  = 0.025
	NIHoldS    = 90.0
	NIStepS    = 0.25
)

type niComp struct{ E, g, tau float64 }

func indentVE(comps []niComp) (ehz, cit, tRamp float64) {
	c := 3 / (4 * math.Sqrt(NIRadiusMm))
	n := len(comps)
	q := make([]float64, n)
	var Einf, E0 float64
	for _, k := range comps {
		Einf += k.E
		E0 += k.E * (1 + k.g)
	}
	if E0 <= 0 {
		return 0, 0, 0
	}
	dt := NIStepS
	var u, F, t float64
	var us, Fs []float64
	hold := -1
	for t < 4000 {
		t += dt
		if hold < 0 {
			F += NIRateNs * dt
		}
		visc := 0.0
		for j, k := range comps {
			q[j] *= math.Exp(-dt / k.tau)
			visc += k.E * k.g * q[j]
		}
		du := (c*F - Einf*u - visc) / E0
		u += du
		for j := range q {
			q[j] += du
		}
		us = append(us, u)
		Fs = append(Fs, F)
		if hold < 0 && math.Pow(u, 2.0/3) >= NIDepthMm {
			hold = len(us) - 1
			tRamp = t
		}
		if hold >= 0 && t-tRamp >= NIHoldS {
			break
		}
	}
	if hold < 0 {
		return 0, 0, 0
	}
	Fm := Fs[hold]
	var sxy, sxx float64
	for i := 0; i <= hold; i++ {
		if Fs[i] >= 0.1*Fm && Fs[i] <= 0.98*Fm {
			sxy += us[i] * Fs[i]
			sxx += us[i] * us[i]
		}
	}
	ehz = sxy / sxx / (4.0 / 3 * math.Sqrt(NIRadiusMm)) * 1000
	hi, hm := math.Pow(us[hold], 2.0/3), math.Pow(us[len(us)-1], 2.0/3)
	cit = 100 * (hm - hi) / hm
	return
}

func apexTension(m *cornea.Model, x []fem.Vec, cx, cy float64) float64 {
	T := m.Md.Tension(x)
	s, n := 0.0, 0.0
	for t := range m.Mesh.Tris {
		ex, ey := m.Centroid(t)
		if math.Hypot(ex-cx, ey-cy) < 0.7 {
			s += T[t]
			n++
		}
	}
	return s / math.Max(n, 1)
}

// Identify is the inverse extension point for the indentation module.
func Identify(m *cornea.Model, b Batch) []Estimate {
	return nil
}
