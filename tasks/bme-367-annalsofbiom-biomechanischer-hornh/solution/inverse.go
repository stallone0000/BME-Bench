package sim

import "math"

type params [4]float64
type row [5]float64 // depth residual followed by derivatives of depth in log coordinates
type gram [5]row

var low = params{7, 42, 7, 48}
var high = params{21, 104, 27, 156}

// Carry the displacement and both memories with their forward sensitivities.
// The force step is implicit at its right endpoint.
func evaluate(force, y []float64, tension float64, p params, b []row) {
	a, m := p[0]/1000, p[1]*math.Pow(tension/.01, NIb)/1000
	al, am := math.Exp(-1/p[2]), math.Exp(-1/p[3])
	den := a*(1+NIgLoc) + m*(1+NIgMem)
	var u, l, h row
	for i, f := range force {
		for j := 0; j < 5; j++ {
			l[j] *= al
			h[j] *= am
		}
		l[3] += l[0] / p[2]
		h[4] += h[0] / p[3]
		du := (.75/math.Sqrt(NIRadiusMm)*1e-6*f - a*(u[0]+NIgLoc*l[0]) - m*(u[0]+NIgMem*h[0])) / den
		u[0] += du
		l[0] += du
		h[0] += du
		depth := 1000 * math.Cbrt(u[0]*u[0])
		b[i][0] = y[i] - depth
		for j := 1; j < 5; j++ {
			z := -a*(u[j]+NIgLoc*l[j]) - m*(u[j]+NIgMem*h[j])
			if j == 1 {
				z -= a * (u[0] + NIgLoc*l[0])
			}
			if j == 2 {
				z -= m * (u[0] + NIgMem*h[0])
			}
			z /= den
			u[j] += z
			l[j] += z
			h[j] += z
			b[i][j] = (2. / 3) * depth / u[0] * u[j]
		}
	}
}

func addOuter(g *gram, r row, w float64) {
	for j := 0; j < 5; j++ {
		for k := 0; k <= j; k++ {
			g[j][k] += w * r[j] * r[k]
		}
	}
}
func step(g gram, p params) params {
	// Weak scale priors and a diagonal stabilizer.
	for i := 1; i <= 4; i++ {
		g[i][i] += 0.001*g[i][i] + .028
		g[i][0] += .028 * math.Log((low[i-1]+high[i-1])*.5/p[i-1])
	}
	for i := 1; i <= 4; i++ {
		for j := i + 1; j <= 4; j++ {
			f := g[j][i] / g[i][i]
			for k := i + 1; k <= j; k++ {
				g[j][k] -= f * g[k][i]
			}
			g[j][0] -= f * g[i][0]
		}
	}
	var d params
	for i := 4; i >= 1; i-- {
		v := g[i][0]
		for j := i + 1; j <= 4; j++ {
			v -= d[j-1] * g[j][i]
		}
		d[i-1] = v / g[i][i]
	}
	for i := range p {
		p[i] = max(low[i], min(high[i], p[i]*math.Exp(max(-.45, min(.45, d[i])))))
	}
	return p
}

// Robust lag contrasts keep an encoder reset local while initializing the tissue fit.
func initialize(g *gram, b []row, y []float64) {
	for i := 9; i < len(y); i++ {
		if y[i] == -999 || y[i-9] == -999 {
			continue
		}
		var r row
		for j := range r {
			r[j] = b[i][j] - b[i-9][j]
		}
		addOuter(g, r, 1/math.Hypot(1, r[0]/.095))
	}
}

type sums struct {
	n, x, xx float64
	s, sx    row
}

func (s *sums) add(r row, x, w float64) {
	s.n += w
	s.x += w * x
	s.xx += w * x * x
	for j, v := range r {
		s.s[j] += w * v
		s.sx[j] += w * x * v
	}
}

type nuisance struct {
	offset, slope, shift float64
	cut                  int
}

func (q nuisance) at(i int, x float64) float64 {
	d := q.offset + x*q.slope
	if i >= q.cut {
		d += q.shift
	}
	return d
}

// Profile out the optical origin and drift. For each possible persistent slip,
// the reduction in weighted residual is a rank-one update in this subspace.
func project(g *gram, b []row, y []float64, prior nuisance, w []float64, scale float64) nuisance {
	var all sums
	var h gram
	for i, r := range b {
		w[i] = 0
		if y[i] == -999 {
			continue
		}
		x := float64(i)/float64(len(y)-1) - .5
		e := (r[0] - prior.at(i, x)) / scale
		w[i] = 1 / (1 + e*e)
		all.add(r, x, w[i])
		addOuter(&h, r, w[i])
	}
	mean := all.x / all.n
	varx := all.xx - mean*all.x
	var centered row
	for j := range centered {
		centered[j] = all.sx[j] - mean*all.s[j]
	}
	addOuter(&h, all.s, -1/all.n)
	addOuter(&h, centered, -1/varx)
	slope := centered[0] / varx
	best := nuisance{all.s[0]/all.n - mean*slope, slope, 0, len(y)}
	var right sums
	var column row
	var penalty float64
	gain := .05
	for i := len(y) - 1; i >= 0; i-- {
		if w[i] == 0 {
			continue
		}
		x := float64(i)/float64(len(y)-1) - .5
		right.add(b[i], x, w[i])
		if right.n < 6 || all.n-right.n < 6 {
			continue
		}
		beta := (right.x - mean*right.n) / varx
		alpha := right.n/all.n - mean*beta
		norm := right.n*(1-alpha) - right.x*beta + .02
		corr := right.s[0] - alpha*all.s[0] - beta*all.sx[0]
		if corr*corr > gain*norm {
			gain = corr * corr / norm
			shift := corr / norm
			best = nuisance{all.s[0]/all.n - mean*slope - alpha*shift, slope - beta*shift, shift, i}
			for j := range column {
				column[j] = right.s[j] - alpha*all.s[j] - beta*all.sx[j]
			}
			penalty = -1 / norm
		}
	}
	addOuter(&h, column, penalty)
	for j := range h {
		for k := range h[j] {
			g[j][k] += h[j][k]
		}
	}
	return best
}

func fit(f, y [][]float64, t []float64) params {
	p := params{14, 73, 17, 102}
	b := make([]row, len(y[0]))
	w := make([]float64, len(b))
	drift := make([]nuisance, len(f))
	for it := 0; it < 21; it++ {
		var g gram
		for j := range f {
			evaluate(f[j], y[j], t[j], p, b)
			if it < 6 {
				initialize(&g, b, y[j])
				continue
			}
			scale := max(.14, 1.2*math.Pow(.6, float64(it-6)))
			if it == 6 {
				scale = 100
			}
			drift[j] = project(&g, b, y[j], drift[j], w, scale)
		}
		p = step(g, p)
	}
	return p
}
