package vek32

import (
	"fmt"
	"github.com/chewxy/math32"
	"github.com/stretchr/testify/require"
	"golang.org/x/exp/rand"
	"golang.org/x/exp/slices"
	"math"
	"testing"
)

const d = 0.001

var empty []float32 = []float32{}
var one []float32 = []float32{1}
var two []float32 = []float32{1, 2}
var three []float32 = []float32{1, 2, 3}
var four []float32 = []float32{1, 2, 3, 4}
var five []float32 = []float32{1, 2, 3, 4, 5}
var eight []float32 = []float32{1, 2, 3, 4, 5, 6, 7, 8} // AVX register
var nine []float32 = []float32{1, 2, 3, 4, 5, 6, 7, 8, 9}
var negOne []float32 = []float32{-1}
var negThree []float32 = []float32{-1, -2, -3}
var negEight []float32 = []float32{-1, -2, -3, -4, -5, -6, -7, -8}
var negNine []float32 = []float32{-1, -2, -3, -4, -5, -6, -7, -8, -9}
var accel []bool = []bool{false, Info().Acceleration}

func TestArithmetic(t *testing.T) {
	for _, accel := range accel {
		SetAcceleration(accel)

		dst := make([]float32, 4)

		require.Panics(t, func() { Add(one, two) })
		require.Empty(t, Add(nil, nil))
		require.Empty(t, Add(empty, empty))
		require.Equal(t, []float32{2}, Add(one, one))
		require.Equal(t, []float32{2, 4, 6, 8, 10, 12, 14, 16}, Add(eight, eight))
		require.Equal(t, []float32{2, 4, 6, 8, 10, 12, 14, 16, 18}, Add(nine, nine))
		dst = Add_Into(dst, three, three)
		require.Equal(t, []float32{2, 4, 6}, dst)
		require.Panics(t, func() { Add_Into(dst, five, five) })
		require.Panics(t, func() { Add_Inplace(five, five) })

		require.Empty(t, AddNumber(nil, 2))
		require.Equal(t, []float32{3}, AddNumber(one, 2))
		require.Equal(t, []float32{3, 4, 5, 6, 7, 8, 9, 10, 11}, AddNumber(nine, 2))

		require.Panics(t, func() { Sub(one, two) })
		require.Equal(t, []float32{0}, Sub(one, one))
		require.Equal(t, []float32{0, 0, 0, 0, 0, 0, 0, 0, 0}, Sub(nine, nine))

		require.Empty(t, SubNumber(empty, 2))
		require.Equal(t, []float32{-1}, SubNumber(one, 2))
		require.Equal(t, []float32{-1, 0, 1, 2, 3, 4, 5, 6, 7}, SubNumber(nine, 2))

		require.Panics(t, func() { Mul(one, two) })
		require.Equal(t, []float32{1}, Mul(one, one))
		require.Equal(t, []float32{1, 4, 9, 16, 25}, Mul(five, five))

		require.Empty(t, MulNumber(empty, 2))
		require.Equal(t, []float32{2}, MulNumber(one, 2))
		require.Equal(t, []float32{2, 4, 6, 8, 10}, MulNumber(five, 2))
		dst = MulNumber_Into(dst, three, 2)
		require.Equal(t, []float32{2, 4, 6}, dst)

		require.Panics(t, func() { Div(one, two) })
		require.Equal(t, []float32{1}, Div(one, one))
		require.Equal(t, []float32{1, 1, 1, 1, 1}, Div(five, five))

		require.Empty(t, DivNumber(empty, 2))
		require.InDeltaSlice(t, []float32{0.5}, DivNumber(one, 2), d)
		require.InDeltaSlice(t, []float32{0.5, 1, 1.5, 2, 2.5}, DivNumber(five, 2), d)

		require.Empty(t, Abs(empty))
		require.Equal(t, one, Abs(negOne))
		require.Equal(t, nine, Abs(negNine))
		dst = Abs_Into(dst, negThree)
		require.Equal(t, three, dst)

		require.Empty(t, Neg(empty))
		require.Equal(t, negOne, Neg(one))
		require.Equal(t, negNine, Neg(nine))

		require.Empty(t, Inv(empty))
		require.Equal(t, one, Inv(one))
		require.InDeltaSlice(t, []float32{1, 0.5, 1. / 3, 0.25, 0.2}, Inv(five), d)
	}
}

func TestDistance(t *testing.T) {
	for _, accel := range accel {
		SetAcceleration(accel)

		require.Panics(t, func() { Dot(nil, empty) })
		require.Panics(t, func() { Dot(one, two) })
		require.Equal(t, float32(1), Dot(one, one))
		require.Equal(t, float32(1*1+2*2+3*3+4*4), Dot(four, four))
		require.Equal(t, float32(1*1+2*2+3*3+4*4+5*5), Dot(five, five))
		require.InDelta(t, 204., Dot(eight, eight), d)
		require.InDelta(t, 285., Dot(nine, nine), d)

		require.Panics(t, func() { Norm(nil) })
		require.InDelta(t, 1., Norm(one), d)
		require.InDelta(t, math32.Sqrt(Dot(eight, eight)), Norm(eight), d)
		require.InDelta(t, math32.Sqrt(Dot(nine, nine)), Norm(nine), d)

		require.Panics(t, func() { Distance(nil, nil) })
		require.Panics(t, func() { Distance(one, two) })
		require.InDelta(t, 0., Distance(one, one), d)
		require.InDelta(t, Norm(Sub(one, negOne)), Distance(one, negOne), d)
		require.InDelta(t, 0., Distance(eight, eight), d)
		require.InDelta(t, Norm(Sub(eight, negEight)), Distance(eight, negEight), d)
		require.InDelta(t, 0., Distance(nine, nine), d)
		require.InDelta(t, Norm(Sub(nine, negNine)), Distance(nine, negNine), d)

		require.Panics(t, func() { ManhattanNorm(nil) })
		require.InDelta(t, 1., ManhattanNorm(one), d)
		require.InDelta(t, Sum(Abs(eight)), ManhattanNorm(eight), d)
		require.InDelta(t, Sum(Abs(nine)), ManhattanNorm(nine), d)

		require.Panics(t, func() { ManhattanDistance(nil, nil) })
		require.Panics(t, func() { ManhattanDistance(one, two) })
		require.InDelta(t, 0., ManhattanDistance(one, one), d)
		require.InDelta(t, Sum(Abs(Sub(one, negOne))), ManhattanDistance(one, negOne), d)
		require.InDelta(t, 0., ManhattanDistance(eight, eight), d)
		require.InDelta(t, Sum(Abs(Sub(eight, negEight))), ManhattanDistance(eight, negEight), d)
		require.InDelta(t, 0., ManhattanDistance(nine, nine), d)
		require.InDelta(t, Sum(Abs(Sub(nine, negNine))), ManhattanDistance(nine, negNine), d)

		require.Panics(t, func() { CosineSimilarity(nil, nil) })
		require.Panics(t, func() { CosineSimilarity(one, two) })
		require.InDelta(t, 1., CosineSimilarity(one, one), d)
		require.InDelta(t, -1., CosineSimilarity(one, negOne), d)
		require.InDelta(t, 1., CosineSimilarity(eight, eight), d)
		require.InDelta(t, -1., CosineSimilarity(eight, negEight), d)
		require.InDelta(t, 0.6666, CosineSimilarity(four, []float32{4, 3, 2, 1}), d)
		require.InDelta(t, 0.6363, CosineSimilarity(five, []float32{5, 4, 3, 2, 1}), d)
	}
}

func TestSpecial(t *testing.T) {
	for _, accel := range accel {
		SetAcceleration(accel)

		dst := make([]float32, 4)

		require.Empty(t, Sin(empty))
		require.InDeltaSlice(t, []float32{0.8415}, Sin(one), d)
		require.InDeltaSlice(t, []float32{0.8415, 0.9093, 0.1411, -0.7568, -0.9589, -0.2794, 0.6570, 0.9894}, Sin(eight), d)
		require.InDeltaSlice(t, []float32{0.8415, 0.9093, 0.1411, -0.7568, -0.9589, -0.2794, 0.6570, 0.9894, 0.4121}, Sin(nine), d)
		require.Panics(t, func() { Sin_Into(dst, nine) })

		require.Empty(t, Cos(empty))
		require.InDeltaSlice(t, Sin(AddNumber(one, math32.Pi/2)), Cos(one), d)
		require.InDeltaSlice(t, Sin(AddNumber(eight, math32.Pi/2)), Cos(eight), d)
		require.InDeltaSlice(t, Sin(AddNumber(nine, math32.Pi/2)), Cos(nine), d)
		require.Panics(t, func() { Cos_Into(dst, nine) })

		const e = 0.001

		require.Empty(t, Exp(empty))
		require.InEpsilonSlice(t, []float32{2.7183}, Exp(one), e)
		require.InEpsilonSlice(t, []float32{2.7183, 7.3891, 20.0855, 54.5982, 148.4132, 403.4288, 1096.6332, 2980.9580}, Exp(eight), e)
		require.InEpsilonSlice(t, []float32{2.7183, 7.3891, 20.0855, 54.5982, 148.4132, 403.4288, 1096.6332, 2980.9580, 8103.0839}, Exp(nine), e)
		require.Panics(t, func() { Exp_Into(dst, nine) })

		require.Empty(t, Log(empty))
		require.True(t, math32.IsNaN(Log([]float32{-1})[0]))
		require.InDeltaSlice(t, one, Log(Exp(one)), d)
		require.InDeltaSlice(t, eight, Log(Exp(eight)), d)
		require.InDeltaSlice(t, nine, Log(Exp(nine)), d)
		require.Panics(t, func() { Log_Into(dst, nine) })

		invln2 := float32(1.4426950408889634)
		invln10 := float32(0.4342944819032518)

		require.Empty(t, Log2(empty))
		require.True(t, math32.IsNaN(Log2([]float32{-1})[0]))
		require.InDeltaSlice(t, MulNumber(Log(one), invln2), Log2(one), d)
		require.InDeltaSlice(t, MulNumber(Log(eight), invln2), Log2(eight), d)
		require.InDeltaSlice(t, MulNumber(Log(nine), invln2), Log2(nine), d)
		require.Panics(t, func() { Log2_Into(dst, nine) })

		require.Empty(t, Log10(empty))
		require.True(t, math32.IsNaN(Log10([]float32{-1})[0]))
		require.InDeltaSlice(t, MulNumber(Log(one), invln10), Log10(one), d)
		require.InDeltaSlice(t, MulNumber(Log(eight), invln10), Log10(eight), d)
		require.InDeltaSlice(t, MulNumber(Log(nine), invln10), Log10(nine), d)
		require.Panics(t, func() { Log10_Into(dst, nine) })
	}
}

func TestConstruction(t *testing.T) {
	for _, accel := range accel {
		SetAcceleration(accel)

		dst := make([]float32, 4)

		require.Equal(t, empty, FromFloat64([]float64{}))
		require.Equal(t, []float32{5}, FromFloat64([]float64{5}))
		require.Equal(t, []float32{5, -5}, FromFloat64([]float64{5, -5}))
		require.Equal(t, []float32{5, -5, 5, 1}, FromFloat64([]float64{5, -5, 5, 1}))
		require.Equal(t, []float32{5, -5, 5, 1, 0}, FromFloat64([]float64{5, -5, 5, 1, 0}))
		require.Panics(t, func() { FromFloat64_Into(dst, []float64{1, 2, 3, 4, 5}) })
	}
}

// TestGoVsSIMD compares the pure-Go and SIMD-accelerated public API implementations
// across sizes and operations.
func TestGoVsSIMD(t *testing.T) {
	if !Info().Acceleration {
		t.Skip("SIMD acceleration not available on this platform")
	}
	origAccel := Info().Acceleration
	defer SetAcceleration(origAccel)

	rng := rand.New(rand.NewSource(7))
	testSizes := make([]int, 0, 135)
	for s := 0; s <= 130; s++ {
		testSizes = append(testSizes, s)
	}
	testSizes = append(testSizes, 257, 1000)

	runPair := func(fn func() []float32) (goRes, simdRes []float32) {
		SetAcceleration(false)
		goRes = fn()
		SetAcceleration(true)
		simdRes = fn()
		return
	}
	runScalar := func(fn func() float32) (goRes, simdRes float32) {
		SetAcceleration(false)
		goRes = fn()
		SetAcceleration(true)
		simdRes = fn()
		return
	}

	for _, size := range testSizes {
		x := make([]float32, size)
		y := make([]float32, size)
		var dotScale float64
		for i := 0; i < size; i++ {
			x[i] = float32(rng.NormFloat64() * 100)
			y[i] = float32(rng.NormFloat64() * 100)
			if x[i] == 0 {
				x[i] = 1
			}
			if y[i] == 0 {
				y[i] = 1
			}
			dotScale += math.Abs(float64(x[i]) * float64(y[i]))
		}
		a := float32(rng.NormFloat64() * 100)
		if a == 0 {
			a = 3.5
		}

		// Arithmetic
		for _, tc := range []struct {
			name string
			fn   func() []float32
		}{
			{"Add", func() []float32 { return Add(x, y) }},
			{"Sub", func() []float32 { return Sub(x, y) }},
			{"Mul", func() []float32 { return Mul(x, y) }},
			{"Div", func() []float32 { return Div(x, y) }},
			{"AddNumber", func() []float32 { return AddNumber(x, a) }},
			{"SubNumber", func() []float32 { return SubNumber(x, a) }},
			{"MulNumber", func() []float32 { return MulNumber(x, a) }},
			{"DivNumber", func() []float32 { return DivNumber(x, a) }},
			{"Abs", func() []float32 { return Abs(x) }},
			{"Neg", func() []float32 { return Neg(x) }},
			{"Inv", func() []float32 { return Inv(x) }},
		} {
			g, s := runPair(tc.fn)
			require.Len(t, s, len(g), "%s size=%d", tc.name, size)
			for i := range g {
				tol := math.Max(1e-5, math.Abs(float64(g[i]))*1e-5)
				require.InDelta(t, float64(g[i]), float64(s[i]), tol, "%s[%d] size=%d", tc.name, i, size)
			}
		}

		// Distance (requires non-empty slices)
		if size == 0 {
			continue
		}
		for _, tc := range []struct {
			name  string
			fn    func() float32
			scale float64
		}{
			{"Dot", func() float32 { return Dot(x, y) }, dotScale},
			{"Norm", func() float32 { return Norm(x) }, 0},
			{"Distance", func() float32 { return Distance(x, y) }, 0},
			{"ManhattanNorm", func() float32 { return ManhattanNorm(x) }, 0},
			{"ManhattanDistance", func() float32 { return ManhattanDistance(x, y) }, 0},
			{"CosineSimilarity", func() float32 { return CosineSimilarity(x, y) }, 1},
		} {
			g, s := runScalar(tc.fn)
			tol := math.Max(1e-5, math.Max(math.Abs(float64(g)), tc.scale)*1e-5)
			require.InDelta(t, float64(g), float64(s), tol, "%s size=%d", tc.name, size)
		}
	}
}

var benchSinkF32 float32

func BenchmarkDistance(b *testing.B) {
	origAccel := Info().Acceleration
	defer SetAcceleration(origAccel)

	sizes := []int{10, 100, 1_000, 10_000, 100_000}
	modes := []struct {
		name  string
		accel bool
	}{
		{"go", false},
		{"simd", true},
	}

	rng := rand.New(rand.NewSource(2))
	for _, size := range sizes {
		x := make([]float32, size)
		y := make([]float32, size)
		for i := 0; i < size; i++ {
			x[i] = float32(rng.NormFloat64() * 100)
			y[i] = float32(rng.NormFloat64() * 100)
		}

		ops := []struct {
			name string
			fn   func() float32
		}{
			{"Dot", func() float32 { return Dot(x, y) }},
			{"Norm", func() float32 { return Norm(x) }},
			{"Distance", func() float32 { return Distance(x, y) }},
			{"ManhattanNorm", func() float32 { return ManhattanNorm(x) }},
			{"ManhattanDistance", func() float32 { return ManhattanDistance(x, y) }},
			{"CosineSimilarity", func() float32 { return CosineSimilarity(x, y) }},
		}

		for _, op := range ops {
			for _, m := range modes {
				if m.accel && !origAccel {
					continue
				}
				b.Run(fmt.Sprintf("%s/%d/%s", op.name, size, m.name), func(b *testing.B) {
					SetAcceleration(m.accel)
					var r float32
					for i := 0; i < b.N; i++ {
						r = op.fn()
					}
					benchSinkF32 = r
				})
			}
		}
	}
}

func BenchmarkArithmetic(b *testing.B) {
	origAccel := Info().Acceleration
	defer SetAcceleration(origAccel)

	sizes := []int{10, 100, 1_000, 10_000, 100_000}
	modes := []struct {
		name  string
		accel bool
	}{
		{"go", false},
		{"simd", true},
	}

	for _, size := range sizes {
		src := make([]float32, size)
		y := make([]float32, size)
		for i := 0; i < size; i++ {
			src[i] = float32((i%7)+1) * 0.5
			y[i] = 1.0
		}

		ops := []struct {
			name string
			fn   func([]float32)
		}{
			{"Add", func(x []float32) { Add_Inplace(x, y) }},
			{"Sub", func(x []float32) { Sub_Inplace(x, y) }},
			{"Mul", func(x []float32) { Mul_Inplace(x, y) }},
			{"Div", func(x []float32) { Div_Inplace(x, y) }},
			{"AddNumber", func(x []float32) { AddNumber_Inplace(x, 0.25) }},
			{"SubNumber", func(x []float32) { SubNumber_Inplace(x, 0.25) }},
			{"MulNumber", func(x []float32) { MulNumber_Inplace(x, 1.0) }},
			{"DivNumber", func(x []float32) { DivNumber_Inplace(x, 1.0) }},
			{"Abs", Abs_Inplace},
			{"Neg", Neg_Inplace},
			{"Inv", Inv_Inplace},
		}

		for _, op := range ops {
			for _, m := range modes {
				if m.accel && !origAccel {
					continue
				}
				b.Run(fmt.Sprintf("%s/%d/%s", op.name, size, m.name), func(b *testing.B) {
					SetAcceleration(m.accel)
					x := slices.Clone(src)
					b.ResetTimer()
					for i := 0; i < b.N; i++ {
						op.fn(x)
					}
					benchSinkF32 = x[0]
				})
			}
		}
	}
}
