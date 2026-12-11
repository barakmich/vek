//go:build arm64

package functions

import (
	"fmt"
	"math"
	"testing"

	"github.com/stretchr/testify/require"
	"golang.org/x/exp/rand"
	"golang.org/x/exp/slices"
)

func nonZeroF64(s []float64) []float64 {
	for i, v := range s {
		if v == 0 {
			s[i] = 1
		}
	}
	return s
}

func nonZeroF32(s []float32) []float32 {
	for i, v := range s {
		if v == 0 {
			s[i] = 1
		}
	}
	return s
}

func requireSliceCloseF64(t *testing.T, expected, actual []float64, relTol float64, msgAndArgs ...any) {
	t.Helper()
	require.Len(t, actual, len(expected), msgAndArgs...)
	for i := range expected {
		tol := math.Max(1e-12, math.Abs(expected[i])*relTol)
		require.InDelta(t, expected[i], actual[i], tol, msgAndArgs...)
	}
}

func requireSliceCloseF32(t *testing.T, expected, actual []float32, relTol float64, msgAndArgs ...any) {
	t.Helper()
	require.Len(t, actual, len(expected), msgAndArgs...)
	for i := range expected {
		tol := math.Max(1e-6, math.Abs(float64(expected[i]))*relTol)
		require.InDelta(t, float64(expected[i]), float64(actual[i]), tol, msgAndArgs...)
	}
}

func TestArithmeticNEON_AllSizes(t *testing.T) {
	rand.Seed(2)

	testSizes := make([]int, 0, 140)
	for s := 0; s <= 130; s++ {
		testSizes = append(testSizes, s)
	}
	testSizes = append(testSizes, 255, 256, 257, 1000, 1001, 10_000)

	for _, size := range testSizes {
		x64 := nonZeroF64(Random[float64](size))
		y64 := nonZeroF64(Random[float64](size))
		a64 := rand.NormFloat64() * 100
		if a64 == 0 {
			a64 = 3.5
		}

		// Binary F64 (IEEE-754 bit-exact)
		for _, tc := range []struct {
			name string
			goFn func([]float64, []float64)
			neFn func([]float64, []float64)
		}{
			{"Add_F64", Add_Go[float64], Add_NEON_F64},
			{"Sub_F64", Sub_Go[float64], Sub_NEON_F64},
			{"Mul_F64", Mul_Go[float64], Mul_NEON_F64},
			{"Div_F64", Div_Go[float64], Div_NEON_F64},
		} {
			g := slices.Clone(x64)
			n := slices.Clone(x64)
			tc.goFn(g, y64)
			tc.neFn(n, y64)
			require.Equal(t, g, n, "%s size=%d", tc.name, size)
		}

		// Scalar F64 (Add/Sub/Mul bit-exact; DivNumber uses 1/a fast-math)
		for _, tc := range []struct {
			name string
			goFn func([]float64, float64)
			neFn func([]float64, float64)
		}{
			{"AddNumber_F64", AddNumber_Go[float64], AddNumber_NEON_F64},
			{"SubNumber_F64", SubNumber_Go[float64], SubNumber_NEON_F64},
			{"MulNumber_F64", MulNumber_Go[float64], MulNumber_NEON_F64},
		} {
			g := slices.Clone(x64)
			n := slices.Clone(x64)
			tc.goFn(g, a64)
			tc.neFn(n, a64)
			require.Equal(t, g, n, "%s size=%d", tc.name, size)
		}
		{
			g := slices.Clone(x64)
			n := slices.Clone(x64)
			DivNumber_Go(g, a64)
			DivNumber_NEON_F64(n, a64)
			requireSliceCloseF64(t, g, n, 1e-14, "DivNumber_F64 size=%d", size)
		}

		// Unary F64 (IEEE-754 bit-exact)
		for _, tc := range []struct {
			name string
			goFn func([]float64)
			neFn func([]float64)
		}{
			{"Abs_F64", Abs_Go_F64, Abs_NEON_F64},
			{"Neg_F64", Neg_Go[float64], Neg_NEON_F64},
			{"Inv_F64", Inv_Go[float64], Inv_NEON_F64},
		} {
			g := slices.Clone(x64)
			n := slices.Clone(x64)
			tc.goFn(g)
			tc.neFn(n)
			require.Equal(t, g, n, "%s size=%d", tc.name, size)
		}

		// Float32
		x32 := nonZeroF32(Random[float32](size))
		y32 := nonZeroF32(Random[float32](size))
		a32 := float32(rand.NormFloat64() * 100)
		if a32 == 0 {
			a32 = 3.5
		}

		for _, tc := range []struct {
			name string
			goFn func([]float32, []float32)
			neFn func([]float32, []float32)
		}{
			{"Add_F32", Add_Go[float32], Add_NEON_F32},
			{"Sub_F32", Sub_Go[float32], Sub_NEON_F32},
			{"Mul_F32", Mul_Go[float32], Mul_NEON_F32},
			{"Div_F32", Div_Go[float32], Div_NEON_F32},
		} {
			g := slices.Clone(x32)
			n := slices.Clone(x32)
			tc.goFn(g, y32)
			tc.neFn(n, y32)
			require.Equal(t, g, n, "%s size=%d", tc.name, size)
		}

		for _, tc := range []struct {
			name string
			goFn func([]float32, float32)
			neFn func([]float32, float32)
		}{
			{"AddNumber_F32", AddNumber_Go[float32], AddNumber_NEON_F32},
			{"SubNumber_F32", SubNumber_Go[float32], SubNumber_NEON_F32},
			{"MulNumber_F32", MulNumber_Go[float32], MulNumber_NEON_F32},
		} {
			g := slices.Clone(x32)
			n := slices.Clone(x32)
			tc.goFn(g, a32)
			tc.neFn(n, a32)
			require.Equal(t, g, n, "%s size=%d", tc.name, size)
		}
		{
			g := slices.Clone(x32)
			n := slices.Clone(x32)
			DivNumber_Go(g, a32)
			DivNumber_NEON_F32(n, a32)
			requireSliceCloseF32(t, g, n, 1e-6, "DivNumber_F32 size=%d", size)
		}

		for _, tc := range []struct {
			name string
			goFn func([]float32)
			neFn func([]float32)
		}{
			{"Abs_F32", Abs_Go_F32, Abs_NEON_F32},
			{"Neg_F32", Neg_Go[float32], Neg_NEON_F32},
			{"Inv_F32", Inv_Go[float32], Inv_NEON_F32},
		} {
			g := slices.Clone(x32)
			n := slices.Clone(x32)
			tc.goFn(g)
			tc.neFn(n)
			require.Equal(t, g, n, "%s size=%d", tc.name, size)
		}
	}
}

func TestArithmeticNEON_UnalignedAndBounds(t *testing.T) {
	rand.Seed(42)

	const sentinel64 = 1234567.89
	const sentinel32 = float32(123456.75)

	// Guard elements before and after the active sub-slice must remain untouched.
	baseX64 := nonZeroF64(Random[float64](90))
	baseY64 := nonZeroF64(Random[float64](90))
	for offX := 1; offX <= 4; offX++ {
		for _, length := range []int{0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 73} {
			y := baseY64[offX : offX+length]
			checkF64 := func(name string, goFn, neFn func([]float64)) {
				bufG := slices.Clone(baseX64)
				bufN := slices.Clone(baseX64)
				bufG[offX-1], bufG[offX+length] = sentinel64, sentinel64
				bufN[offX-1], bufN[offX+length] = sentinel64, sentinel64
				goFn(bufG[offX : offX+length])
				neFn(bufN[offX : offX+length])
				require.Equal(t, sentinel64, bufN[offX-1], "%s pre-sentinel off=%d len=%d", name, offX, length)
				require.Equal(t, sentinel64, bufN[offX+length], "%s post-sentinel off=%d len=%d", name, offX, length)
				requireSliceCloseF64(t, bufG[offX:offX+length], bufN[offX:offX+length], 1e-14, "%s off=%d len=%d", name, offX, length)
			}
			checkF64("Add_F64", func(x []float64) { Add_Go(x, y) }, func(x []float64) { Add_NEON_F64(x, y) })
			checkF64("Sub_F64", func(x []float64) { Sub_Go(x, y) }, func(x []float64) { Sub_NEON_F64(x, y) })
			checkF64("Mul_F64", func(x []float64) { Mul_Go(x, y) }, func(x []float64) { Mul_NEON_F64(x, y) })
			checkF64("Div_F64", func(x []float64) { Div_Go(x, y) }, func(x []float64) { Div_NEON_F64(x, y) })
			checkF64("AddNumber_F64", func(x []float64) { AddNumber_Go(x, 3.25) }, func(x []float64) { AddNumber_NEON_F64(x, 3.25) })
			checkF64("SubNumber_F64", func(x []float64) { SubNumber_Go(x, 3.25) }, func(x []float64) { SubNumber_NEON_F64(x, 3.25) })
			checkF64("MulNumber_F64", func(x []float64) { MulNumber_Go(x, 3.25) }, func(x []float64) { MulNumber_NEON_F64(x, 3.25) })
			checkF64("DivNumber_F64", func(x []float64) { DivNumber_Go(x, 3.25) }, func(x []float64) { DivNumber_NEON_F64(x, 3.25) })
			checkF64("Abs_F64", Abs_Go_F64, Abs_NEON_F64)
			checkF64("Neg_F64", Neg_Go[float64], Neg_NEON_F64)
			checkF64("Inv_F64", Inv_Go[float64], Inv_NEON_F64)
		}
	}

	baseX32 := nonZeroF32(Random[float32](95))
	baseY32 := nonZeroF32(Random[float32](95))
	for offX := 1; offX <= 8; offX++ {
		for _, length := range []int{0, 1, 2, 3, 4, 5, 15, 16, 17, 31, 32, 33, 73} {
			y := baseY32[offX : offX+length]
			checkF32 := func(name string, goFn, neFn func([]float32)) {
				bufG := slices.Clone(baseX32)
				bufN := slices.Clone(baseX32)
				bufG[offX-1], bufG[offX+length] = sentinel32, sentinel32
				bufN[offX-1], bufN[offX+length] = sentinel32, sentinel32
				goFn(bufG[offX : offX+length])
				neFn(bufN[offX : offX+length])
				require.Equal(t, sentinel32, bufN[offX-1], "%s pre-sentinel off=%d len=%d", name, offX, length)
				require.Equal(t, sentinel32, bufN[offX+length], "%s post-sentinel off=%d len=%d", name, offX, length)
				requireSliceCloseF32(t, bufG[offX:offX+length], bufN[offX:offX+length], 1e-6, "%s off=%d len=%d", name, offX, length)
			}
			checkF32("Add_F32", func(x []float32) { Add_Go(x, y) }, func(x []float32) { Add_NEON_F32(x, y) })
			checkF32("Sub_F32", func(x []float32) { Sub_Go(x, y) }, func(x []float32) { Sub_NEON_F32(x, y) })
			checkF32("Mul_F32", func(x []float32) { Mul_Go(x, y) }, func(x []float32) { Mul_NEON_F32(x, y) })
			checkF32("Div_F32", func(x []float32) { Div_Go(x, y) }, func(x []float32) { Div_NEON_F32(x, y) })
			checkF32("AddNumber_F32", func(x []float32) { AddNumber_Go(x, 3.25) }, func(x []float32) { AddNumber_NEON_F32(x, 3.25) })
			checkF32("SubNumber_F32", func(x []float32) { SubNumber_Go(x, 3.25) }, func(x []float32) { SubNumber_NEON_F32(x, 3.25) })
			checkF32("MulNumber_F32", func(x []float32) { MulNumber_Go(x, 3.25) }, func(x []float32) { MulNumber_NEON_F32(x, 3.25) })
			checkF32("DivNumber_F32", func(x []float32) { DivNumber_Go(x, 3.25) }, func(x []float32) { DivNumber_NEON_F32(x, 3.25) })
			checkF32("Abs_F32", Abs_Go_F32, Abs_NEON_F32)
			checkF32("Neg_F32", Neg_Go[float32], Neg_NEON_F32)
			checkF32("Inv_F32", Inv_Go[float32], Inv_NEON_F32)
		}
	}
}

func BenchmarkArithmeticNEON(b *testing.B) {
	for _, size := range sizes {
		x64 := make([]float64, size)
		y64 := make([]float64, size)
		x32 := make([]float32, size)
		y32 := make([]float32, size)
		for i := 0; i < size; i++ {
			x64[i] = float64((i%7)+1) * 0.5
			y64[i] = 1.0
			x32[i] = float32((i%7)+1) * 0.5
			y32[i] = 1.0
		}

		opsF64 := []struct {
			name string
			goFn func([]float64)
			neFn func([]float64)
		}{
			{"add", func(x []float64) { Add_Go(x, y64) }, func(x []float64) { Add_NEON_F64(x, y64) }},
			{"sub", func(x []float64) { Sub_Go(x, y64) }, func(x []float64) { Sub_NEON_F64(x, y64) }},
			{"mul", func(x []float64) { Mul_Go(x, y64) }, func(x []float64) { Mul_NEON_F64(x, y64) }},
			{"div", func(x []float64) { Div_Go(x, y64) }, func(x []float64) { Div_NEON_F64(x, y64) }},
			{"addnum", func(x []float64) { AddNumber_Go(x, 0.25) }, func(x []float64) { AddNumber_NEON_F64(x, 0.25) }},
			{"subnum", func(x []float64) { SubNumber_Go(x, 0.25) }, func(x []float64) { SubNumber_NEON_F64(x, 0.25) }},
			{"mulnum", func(x []float64) { MulNumber_Go(x, 1.0) }, func(x []float64) { MulNumber_NEON_F64(x, 1.0) }},
			{"divnum", func(x []float64) { DivNumber_Go(x, 1.0) }, func(x []float64) { DivNumber_NEON_F64(x, 1.0) }},
			{"abs", Abs_Go_F64, Abs_NEON_F64},
			{"neg", Neg_Go[float64], Neg_NEON_F64},
			{"inv", Inv_Go[float64], Inv_NEON_F64},
		}
		for _, op := range opsF64 {
			b.Run(fmt.Sprintf("%s_go_f64_%d", op.name, size), func(b *testing.B) {
				buf := slices.Clone(x64)
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					op.goFn(buf)
				}
				benchSinkF64 = buf[0]
			})
			b.Run(fmt.Sprintf("%s_neon_f64_%d", op.name, size), func(b *testing.B) {
				buf := slices.Clone(x64)
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					op.neFn(buf)
				}
				benchSinkF64 = buf[0]
			})
		}

		opsF32 := []struct {
			name string
			goFn func([]float32)
			neFn func([]float32)
		}{
			{"add", func(x []float32) { Add_Go(x, y32) }, func(x []float32) { Add_NEON_F32(x, y32) }},
			{"sub", func(x []float32) { Sub_Go(x, y32) }, func(x []float32) { Sub_NEON_F32(x, y32) }},
			{"mul", func(x []float32) { Mul_Go(x, y32) }, func(x []float32) { Mul_NEON_F32(x, y32) }},
			{"div", func(x []float32) { Div_Go(x, y32) }, func(x []float32) { Div_NEON_F32(x, y32) }},
			{"addnum", func(x []float32) { AddNumber_Go(x, 0.25) }, func(x []float32) { AddNumber_NEON_F32(x, 0.25) }},
			{"subnum", func(x []float32) { SubNumber_Go(x, 0.25) }, func(x []float32) { SubNumber_NEON_F32(x, 0.25) }},
			{"mulnum", func(x []float32) { MulNumber_Go(x, 1.0) }, func(x []float32) { MulNumber_NEON_F32(x, 1.0) }},
			{"divnum", func(x []float32) { DivNumber_Go(x, 1.0) }, func(x []float32) { DivNumber_NEON_F32(x, 1.0) }},
			{"abs", Abs_Go_F32, Abs_NEON_F32},
			{"neg", Neg_Go[float32], Neg_NEON_F32},
			{"inv", Inv_Go[float32], Inv_NEON_F32},
		}
		for _, op := range opsF32 {
			b.Run(fmt.Sprintf("%s_go_f32_%d", op.name, size), func(b *testing.B) {
				buf := slices.Clone(x32)
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					op.goFn(buf)
				}
				benchSinkF32 = buf[0]
			})
			b.Run(fmt.Sprintf("%s_neon_f32_%d", op.name, size), func(b *testing.B) {
				buf := slices.Clone(x32)
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					op.neFn(buf)
				}
				benchSinkF32 = buf[0]
			})
		}
	}
}
