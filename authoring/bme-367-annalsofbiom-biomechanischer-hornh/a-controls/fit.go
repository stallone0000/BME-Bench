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

// Soft-L1 regression. Use an independent local median detector for slips,
// then refit the size of the step jointly with drift and contact parameters.
func detect(b []row, y []float64) int {
	median := func(i int) float64 {
		var a [5]float64
		n := 0
		for j := i; j < i+5; j++ {
			if y[j] == -999 {
				continue
			}
			k := n
			for k > 0 && a[k-1] > b[j][0] {
				a[k] = a[k-1]
				k--
			}
			a[k] = b[j][0]
			n++
		}
		if n < 3 {
			return math.NaN()
		}
		return .5 * (a[(n-1)/2] + a[n/2])
	}
	best, k := .145, len(b)
	for i := 10; i+10 <= len(b); i++ {
		d1 := median(i) - median(i-5)
		d2 := median(i+5) - median(i-10)
		if d1*d2 > 0 {
			score := math.Min(math.Abs(d1), math.Abs(d2))
			if score > best {
				best, k = score, i
			}
		}
	}
	return k
}

func robust(g *gram, b []row, y []float64, prior nuisance, scale float64) (nuisance, float64) {
	var all, right sums
	var h gram
	score := 0.
	for i, r := range b {
		if y[i] == -999 {
			continue
		}
		x := float64(i)/float64(len(y)-1) - .5
		e := (r[0] - prior.at(i, x)) / scale
		w := 1 / math.Hypot(1, e)
		score += 1/w - 1
		all.add(r, x, w)
		if i >= prior.cut {
			right.add(r, x, w)
		}
		addOuter(&h, r, w)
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
	beta := (right.x - mean*right.n) / varx
	alpha := right.n/all.n - mean*beta
	norm := right.n*(1-alpha) - right.x*beta + .02
	var col row
	for j := range col {
		col[j] = right.s[j] - alpha*all.s[j] - beta*all.sx[j]
	}
	shift := col[0] / norm
	q := nuisance{all.s[0]/all.n - mean*slope - alpha*shift, slope - beta*shift, shift, prior.cut}
	addOuter(&h, col, -1/norm)
	for j := range h {
		for k := range h[j] {
			g[j][k] += h[j][k]
		}
	}
	return q, score
}

func fit(f, y [][]float64, t []float64) params {
	best := math.Inf(1)
	var result params
	b := make([]row, len(y[0]))
	for _, start := range []params{{14, 73, 17, 102}, {10, 58, 10, 66}, {18, 90, 23, 135}} {
		drift := make([]nuisance, len(f))
		p := start
		for it := 0; it < 24; it++ {
			var g gram
			score := 0.
			for j := range f {
				evaluate(f[j], y[j], t[j], p, b)
				if it == 0 {
					drift[j].cut = len(b)
				}
				if it == 7 || it == 13 {
					drift[j].cut = detect(b, y[j])
				}
				scale := max(.065, 1.5*math.Pow(.58, float64(it)))
				if it == 0 {
					scale = 100
				}
				q, loss := robust(&g, b, y[j], drift[j], scale)
				drift[j] = q
				score += loss
			}
			if it == 23 && score < best {
				best, result = score, p
			}
			p = step(g, p)
		}
	}
	return result
}
